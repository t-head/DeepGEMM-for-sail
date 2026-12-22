#pragma once
#include <type_traits>
#include <hggc_runtime.h>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <cstdint>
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
};
}

#ifndef DG_MHC_ARGS_ONLY
#include <cutlass/cutlass.h>
#include <cutlass/arch/memory.h>
#include <cute/arch/copy_ppu.hpp>
#include <cute/arch/copy_ppu0015_aiu.hpp>
#include <cute/arch/mma_ppu0015.hpp>
#include <cute/arch/util.hpp>
#include <deep_gemm/tix/cvt.cuh>
#include <deep_gemm/tix/ld_st.cuh>

namespace deep_gemm::mhc::primitives {

CUTLASS_DEVICE void cp_async_16(void* dst, const void* src, const bool pred) {
#if defined(__HGGC_ARCH__)
    const uint32_t dst_addr = cute::cast_smem_ptr_to_uint(dst);
    const uint32_t src_size = pred ? 16 : 0;
    asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::
                 "r"(dst_addr), "l"(src), "r"(src_size));
#endif
}

CUTLASS_DEVICE void ldsm_x4(const void* smem_ptr,
                            uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
    cute::PPU_U32x4_LDSM_N::copy(*reinterpret_cast<const cute::uint128_t*>(smem_ptr), d0, d1, d2, d3);
}

CUTLASS_DEVICE void ldsm_x2(const void* smem_ptr, uint32_t& d0, uint32_t& d1) {
    cute::PPU_U32x2_LDSM_N::copy(*reinterpret_cast<const cute::uint128_t*>(smem_ptr), d0, d1);
}

CUTLASS_DEVICE void mma_bf16_m16n16k16(
    float* d,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    cute::PPU0015_16x16x16_F32BF16BF16F32_TN::fma(
        d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
        a0, a1, a2, a3, b0, b1, b2, b3,
        d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]);
}

CUTLASS_DEVICE void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    cute::PPU0015_16x8x16_F32BF16BF16F32_TN::fma(
        d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
}

CUTLASS_DEVICE uint4 ld_smem_v4(uint32_t addr) {
    uint4 v;
    cutlass::arch::shared_load<16>(&v, addr);
    return v;
}

CUTLASS_DEVICE void st_smem_v4(uint32_t addr, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    const uint4 v = make_uint4(x, y, z, w);
    cutlass::arch::shared_store<16>(addr, &v);
}

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
namespace tc02 {

using AiuLoadA = cute::PPU0015_AIU_LOAD<
    cute::C<64 * 64 * 16>, __ppu_bfloat16, false, 64, 64, true>;
using AiuLoadB = cute::PPU0015_AIU_LOAD<
    cute::C<32 * 32 * 32>, float, false, 32, 32, true>;

// SDK coordinates: (column, row, cube, stage).
using BTileLoad = cute::PPU0015_TSM_LD_SWZL<float, 32, 32, true, false, 2>;
static_assert(BTileLoad::lbo == 64 && BTileLoad::sbo == 1 && BTileLoad::swzl_mode == 0);

// Linear 2D BF16 row copy via actlize PPU0015_AIU_LOAD (Swzl=false).
template<int H>
CUTLASS_DEVICE void aiu_copy_row_bf16(void* smem_dst, const void* gmem_src) {
    static_assert(H % 64 == 0, "aiu_copy_row_bf16 requires H % 64 == 0");
    cute::AiuDesc desc;
    desc.init(reinterpret_cast<const uint8_t*>(gmem_src), H / 64, 64, 64);
    cute::PPU0015_AIU_LOAD<cute::C<H * 16>, __ppu_bfloat16, false, H / 64, 64, false>::copy(
        smem_dst, gmem_src, desc, 0, 0, 0);
}

// Batched 3D/policy-specialized AIU bulk-tensor loads (not covered by 2D n=1 PPU0015_AIU_LOAD).
template<int H>
CUTLASS_DEVICE void aiu_load_fn_quad_f32(float* dst, const float* fn, int k_col) {
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b32"
        "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
        :: "r"((void*)dst), "l"(fn),
           "r"(H), "r"(24), "r"(4), "r"(32), "r"(24), "r"(4),
           "l"(uint64_t(4 * H * 4)), "l"(uint64_t(H * 4)),
           "r"(k_col), "r"(0), "r"(0), "r"(0));
}

template<int H, int ResidualRows, int K, int ASwizzle>
CUTLASS_DEVICE void aiu_load_res_quad_bf16(__ppu_bfloat16* dst, const __ppu_bfloat16* res,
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
CUTLASS_DEVICE void aiu_load_res_all_k64(__ppu_bfloat16* dst, const __ppu_bfloat16* res_tile,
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
CUTLASS_DEVICE void aiu_load_x_k64(__ppu_bfloat16* dst, const __ppu_bfloat16* x_tile,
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
CUTLASS_DEVICE void aiu_load_fn_pair_k64(__ppu_bfloat16* dst, const __ppu_bfloat16* fn_ptr, int k_off) {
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
// Partials: [tile, split, 64 tokens, 24 projections + residual square sum + pre-mix square sum].
// Keep BF16 rounding boundaries and route, TF32 and Split-K accumulation order.
constexpr int M = 64, P = 26;

// Monotonic 64-bit phase barrier:
// - Counters advance by S per launch with no exit barrier or counter reset.
// - On PPU1.5, per-warp store queues drain via __ppu_threadfence_uncache()
//   (s.wait vstcnt/sstcnt) before __syncthreads(), then tid==0 issues a single
//   CTA-level ppu.fence.acq_rel.gpu (wbinv) to flush shared L1 before atomicAdd.
// - Volatile polling avoids cache invalidation on every spin iteration and
//   prevents spin-loop elision; a GPU-scope fence after spin exit acquires
//   cross-CU visibility before releasing consumer warps.
template<int S>
__device__ __forceinline__ uint64_t phase_barrier_arrive_u64(int* counters, int tid, int flag_idx) {
    __ppu_threadfence_uncache();
    __syncthreads();
    uint64_t target = 0;
    if (tid == 0) {
        asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
        auto* ptr = reinterpret_cast<unsigned long long*>(counters) + flag_idx;
        const unsigned long long prev = atomicAdd(ptr, 1ULL);
        const unsigned long long tgt = (prev / static_cast<unsigned long long>(S) + 1ULL) * static_cast<unsigned long long>(S);
        target = (prev + 1ULL == tgt) ? 0ULL : static_cast<uint64_t>(tgt);
    }
    return target;
}

__device__ __forceinline__ void phase_barrier_wait_u64(int* counters, int tid, int flag_idx, uint64_t target) {
    if (tid == 0) {
        if (target != 0ULL) {
            const volatile unsigned long long* vptr =
                reinterpret_cast<const volatile unsigned long long*>(counters) + flag_idx;
            #pragma unroll 1
            while (*vptr < target) {}
        }
        asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
    }
    __syncthreads();
}

template<int S>
__device__ __forceinline__ uint64_t phase_barrier_arrive_cg_u64(int* counters, int tid, int flag_idx) {
    __ppu_threadfence_uncache();
    __syncthreads();
    uint64_t target = 0;
    if (tid == 0) {
        auto* ptr = reinterpret_cast<unsigned long long*>(counters) + flag_idx;
        const unsigned long long prev = atomicAdd(ptr, 1ULL);
        const unsigned long long tgt = (prev / static_cast<unsigned long long>(S) + 1ULL) * static_cast<unsigned long long>(S);
        target = (prev + 1ULL == tgt) ? 0ULL : static_cast<uint64_t>(tgt);
    }
    return target;
}

__device__ __forceinline__ void phase_barrier_wait_cg_async_u64(int* counters, int tid, int flag_idx, uint64_t target) {
    if (tid == 0 && target != 0ULL) {
        const volatile unsigned long long* vptr =
            reinterpret_cast<const volatile unsigned long long*>(counters) + flag_idx;
        #pragma unroll 1
        while (*vptr < target) {}
    }
    cute::cp_async_wait<0>();
    __syncthreads();
}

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

template<int H>
__device__ __forceinline__ void store_mxfp4_vec(Args a, uint4 output, int token, int hidden,
                                                bool valid, uint32_t local_amax) {
    uint32_t fp4_word, sf_word;
    quantize_mxfp4_word(output, local_amax, fp4_word, sf_word);
    if (valid) {
        *reinterpret_cast<uint32_t*>(a.y_fp4 + int64_t(token) * (H / 2) + (hidden >> 1)) = fp4_word;
        if ((hidden & 127) == 0) {
            a.y_fp4_sf[int64_t(token) * (H / 128) + (hidden >> 7)] = sf_word;
        }
    }
}

template<int H, bool StoreBF16, bool StoreFP8, int SFBlockM, int Parts=1, bool PerTokenFP8=false, bool StreamingOut=false, bool StoreFP4=false>
__device__ __forceinline__ uint32_t store_norm(Args a, const uint4* values, int token, int hidden,
                                              __ppu_bfloat16* bf16_dst, bool valid) {
    if constexpr(StoreBF16) if(valid) {
        #pragma unroll
        for(int part=0;part<Parts;++part) {
            if constexpr(StreamingOut) {
                if (a.tokens >= 3200) {
                    const uint4 v = values[part];
                    tix::st_global_wt_v4(bf16_dst + part * 128, v);
                } else {
                    *reinterpret_cast<uint4*>(bf16_dst+part*128)=values[part];
                }
            } else {
                *reinterpret_cast<uint4*>(bf16_dst+part*128)=values[part];
            }
        }
    }
    uint32_t amax[Parts];
    if constexpr(PerTokenFP8 || StoreFP8 || StoreFP4) {
        #pragma unroll
        for(int part=0;part<Parts;++part) {
            amax[part] = bf16x8_amax_u16(values[part]);
        }
    }
    if constexpr(StoreFP4) {
        #pragma unroll
        for(int part=0;part<Parts;++part) {
            store_mxfp4_vec<H>(a, values[part], token, hidden + part * 128, valid, amax[part]);
        }
    }
    if constexpr(PerTokenFP8) {
        uint32_t maximum = amax[0];
        #pragma unroll
        for(int part=1;part<Parts;++part) {
            maximum = max(maximum, amax[part]);
        }
        return maximum;
    } else if constexpr(StoreFP8) {
        uint32_t exponent[Parts],converted[Parts][Parts==2 ? 2 : 4];
        __ppu_bfloat162 inverse[Parts];
        #pragma unroll
        for(int shift=1;shift<=2;shift*=2) {
            #pragma unroll
            for(int part=0;part<Parts;++part)
                amax[part]=max(amax[part],__shfl_xor_sync(0xffffffff,amax[part],shift));
        }
        #pragma unroll
        for(int part=0;part<Parts;++part) {
            exponent[part]=max((amax[part]+31u)>>7,113u)-8u;
            inverse[part]=DG_BF162BF162(DG_USHORT_AS_BF16((254u-exponent[part])<<7));
        }
        if constexpr(Parts==2) {
            #pragma unroll
            for(int i=0;i<2;++i) {
                #pragma unroll
                for(int part=0;part<Parts;++part) {
                    const auto* pairs=reinterpret_cast<const __ppu_bfloat162*>(values+part);
                    const float2 lo=DG_BF1622FLOAT2(__hmul2(pairs[i*2],inverse[part]));
                    const float2 hi=DG_BF1622FLOAT2(__hmul2(pairs[i*2+1],inverse[part]));
                    converted[part][i]=__hg_fp8x4_e4m3(make_float4(lo.x,lo.y,hi.x,hi.y)).__x;
                }
            }
        } else {
            #pragma unroll
            for(int i=0;i<4;++i) {
                #pragma unroll
                for(int part=0;part<Parts;++part) {
                    const auto* pairs=reinterpret_cast<const __ppu_bfloat162*>(values+part);
                    const float2 scaled=DG_BF1622FLOAT2(__hmul2(pairs[i],inverse[part]));
                    converted[part][i]=__hg_fp8x2_e4m3(scaled).__x;
                }
            }
        }
        #pragma unroll
        for(int part=0;part<Parts;++part) {
            uint2 packed;
            if constexpr(Parts==2) packed={converted[part][0],converted[part][1]};
            else packed={converted[part][0]|(converted[part][1]<<16),converted[part][2]|(converted[part][3]<<16)};
            const uint32_t pair=__byte_perm(exponent[part],__shfl_xor_sync(0xffffffff,exponent[part],4),0x1140);
            const uint32_t word=__byte_perm(pair,__shfl_xor_sync(0xffffffff,pair,8),0x5410);
            if(valid) {
                if constexpr(StreamingOut) {
                    if (a.tokens >= 3200) {
                        tix::st_global_wt_v2(a.y_fp8+int64_t(token)*H+hidden+part*128, packed);
                    } else {
                        *reinterpret_cast<uint2*>(a.y_fp8+int64_t(token)*H+hidden+part*128)=packed;
                    }
                } else {
                    *reinterpret_cast<uint2*>(a.y_fp8+int64_t(token)*H+hidden+part*128)=packed;
                }
                if(hidden%128==0) {
                    a.primary_sf[int64_t(token)*a.sf_stride_token+(hidden/128+part)*a.sf_stride_word]=word;
                    if constexpr(SFBlockM>0) {
                        const int row=token%SFBlockM;
                        const int64_t index=int64_t(token/SFBlockM)*((int64_t(SFBlockM)+127)&~int64_t(127))+
                            (row&~127)+(row&31)*4+((row>>5)&3);
                        a.shared_sf[(hidden/128+part)*a.shared_sf_stride_word+index]=word;
                    }
                }
            }
        }
    }
    return 0;
}

__device__ __forceinline__ void compute_token_fp8_scale(float maximum, float& scale, float& inverse) {
    const float amax = fmaxf(maximum, 1e-10f);
    scale = amax * (1.0f / 448.0f);
    inverse = __fdividef(448.0f, amax);
}

template<int H, int Lanes, bool StreamingOut=false, class Load>
__device__ __forceinline__ void store_token_fp8(Args a, Load load,
                                               uint32_t maximum, int token, bool valid) {
    #pragma unroll
    for(int shift=1;shift<Lanes;shift*=2)
        maximum=max(maximum,__shfl_xor_sync(0xffffffff,maximum,shift,Lanes));
    float scale, inverse;
    compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(maximum)), scale, inverse);
    const int lane=threadIdx.x%Lanes;
    if(valid) {
        if(lane==0) reinterpret_cast<float*>(a.primary_sf)[int64_t(token)*a.sf_stride_token]=scale;
        uint8_t* dst=a.y_fp8+int64_t(token)*H+lane*8;
        #pragma unroll
        for(int group=0;group<H/(Lanes*32);++group) {
            uint4 input[4];
            #pragma unroll
            for(int part=0;part<4;++part)
                input[part]=load(group*4+part);
            #pragma unroll
            for(int part=0;part<4;++part) {
                const auto* pairs=reinterpret_cast<const __ppu_bfloat162*>(input+part);
                uint2 packed;
                #pragma unroll
                for(int i=0;i<2;++i) {
                    const float2 lo=DG_BF1622FLOAT2(pairs[i*2]);
                    const float2 hi=DG_BF1622FLOAT2(pairs[i*2+1]);
                    reinterpret_cast<uint32_t*>(&packed)[i]=__hg_fp8x4_e4m3(
                        make_float4(lo.x*inverse,lo.y*inverse,hi.x*inverse,hi.y*inverse)).__x;
                }
                if constexpr(StreamingOut) {
                    tix::st_global_wt_v2(dst+(group*4+part)*Lanes*8, packed);
                } else {
                    *reinterpret_cast<uint2*>(dst+(group*4+part)*Lanes*8)=packed;
                }
            }
        }
    }
}

__device__ __forceinline__ uint4 mix_normal_fragment(const uint4 (&input)[4], const float (&weights)[4],
                                                     float& square_sum) {
    float values[8]={};
    #pragma unroll
    for(int route=0;route<4;++route) {
        const auto* pairs=reinterpret_cast<const __ppu_bfloat162*>(&input[route]);
        #pragma unroll
        for(int i=0;i<4;++i) {
            const float2 v=DG_BF1622FLOAT2(pairs[i]);
            values[2*i]=fmaf(v.x,weights[route],values[2*i]);
            values[2*i+1]=fmaf(v.y,weights[route],values[2*i+1]);
        }
    }
    uint4 packed;
    #pragma unroll
    for(int i=0;i<4;++i) {
        const auto rounded=DG_FLOATS2BF162_RN(values[2*i],values[2*i+1]);
        reinterpret_cast<__ppu_bfloat162*>(&packed)[i]=rounded;
        const float2 v=DG_BF1622FLOAT2(rounded);
        square_sum=fmaf(v.x,v.x,square_sum);
        square_sum=fmaf(v.y,v.y,square_sum);
    }
    return packed;
}

template<int H, int Tiles, class Step>
__device__ __forceinline__ float mix_normal_row(const __ppu_bfloat16* __restrict__ residual,
                                                __ppu_bfloat16* __restrict__ mixed, float pre, int lane, Step step) {
    constexpr int TileWidth=256;
    static_assert(H%(Tiles*TileWidth)==0);
    float weights[4];
    #pragma unroll
    for(int route=0;route<4;++route)
        weights[route]=__shfl_sync(0xffffffff,pre,route);
    float square_sum=0.f;
    for(int h=lane*8;h<H;h+=Tiles*TileWidth) {
        uint4 input[Tiles][4];
        #pragma unroll
        for(int tile=0;tile<Tiles;++tile) {
            #pragma unroll
            for(int route=0;route<4;++route)
                input[tile][route]=*reinterpret_cast<const uint4*>(residual+route*H+h+tile*TileWidth);
        }
        if constexpr(Tiles>1 && Tiles<7) asm volatile("" ::: "memory");
        #pragma unroll
        for(int tile=0;tile<Tiles;++tile) {
            step(h/TileWidth+tile);
            const uint4 packed=mix_normal_fragment(input[tile],weights,square_sum);
            *reinterpret_cast<uint4*>(mixed+h+tile*TileWidth)=packed;
        }
    }
    for(int offset=16;offset;offset/=2)
        square_sum+=__shfl_xor_sync(0xffffffff,square_sum,offset);
    return square_sum;
}

template<int H, int S, int Iters, bool FullRows=false,
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=false,
         bool Shifted=true, int Warps=4, bool LocalCompletion=false, bool Contiguous=false, bool StoreFP4=false>
__device__ void finish(Args a, int block_m, __ppu_bfloat16* norm_tile, int first_row=0, int row_limit=M) {
    constexpr bool InterleaveNorm = Shifted && Iters==20;
    static_assert(!Shifted || Warps==4);
    static_assert(!Contiguous || (!Shifted && StoreBF16 && !StoreFP8 && Warps==2 && !LocalCompletion));
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int remaining=a.tokens-block_m*M;
    int rows=FullRows ? M : (remaining<M ? ((remaining+Warps-1)&-Warps) : M);
    rows=Contiguous ? row_limit : min(rows,row_limit);
    constexpr int CachedTiles=Contiguous ? H/(2*256) : 0;
    uint4 cached_weight[CachedTiles ? CachedTiles : 1];
    if constexpr(CachedTiles>0) {
        #pragma unroll
        for(int tile=0;tile<CachedTiles;++tile)
            cached_weight[tile]=*reinterpret_cast<const uint4*>(a.weight+tile*256+lane*8);
    }
    for (int i=first_row+warp; i<rows; i+=Warps) {
        const int mb=Contiguous ? i/M : block_m;
        const int row=Contiguous ? i%M : i;
        const int t=Contiguous ? i : mb*M+row;
        const bool valid=Contiguous || FullRows || t<a.tokens;
        uint32_t token_amax=0;
        constexpr bool EarlyPartials = S==5 || S==12;
        float early[EarlyPartials ? S : 1];
        if constexpr(EarlyPartials) {
            const volatile float* source=a.partials+(int64_t)mb*S*M*P+row*P;
            #pragma unroll
            for(int split=0;split<S;++split)
                if(lane<26) early[split]=source[split*M*P+lane];
        }
        if constexpr(Shifted) {
            for(int pos=threadIdx.x*8;pos<4*H;pos+=128*8) {
                int token=mb*M+row-warp+pos/H;
                primitives::cp_async_16(norm_tile+pos,a.y+(int64_t)token*H+pos%H,FullRows || token<a.tokens);
            }
            if constexpr(S==5 || S==6 || S==12) {
                if(mb*16+first_row/4==blockIdx.x) {
                    for(int pos=threadIdx.x*8;pos<H;pos+=128*8)
                        primitives::cp_async_16(norm_tile+4*H+pos,a.weight+pos,true);
                }
            } else {
                for(int pos=threadIdx.x*8;pos<H;pos+=128*8)
                    primitives::cp_async_16(norm_tile+4*H+pos,a.weight+pos,true);
            }
            cute::cp_async_fence();
        }
        float v=0, sq=0, usq=0;
        const volatile float* p=a.partials+(int64_t)mb*S*M*P+row*P;
        if constexpr(EarlyPartials) {
            #pragma unroll
            for(int split=0;split<S;++split)
                if(lane<26) v+=early[split];
        } else {
            if constexpr(S==80 || S==40 || !Shifted) {
                for(int split=0;split<S;split+=8) {
                    float values[8];
                    #pragma unroll
                    for(int j=0;j<8;++j) if(lane<26 && (S%8==0 || split+j<S)) values[j]=p[(split+j)*M*P+lane];
                    #pragma unroll
                    for(int j=0;j<8;++j) if(lane<26 && (S%8==0 || split+j<S)) v+=values[j];
                }
            } else {
            for(int split=0;split<S;++split)
                if(lane<26) v+=p[split*M*P+lane];
            }
        }
        sq=__shfl_sync(0xffffffff,v,24);
        usq=__shfl_sync(0xffffffff,v,25);
        if(lane>=24) v=0.f;
        if(lane<24) {
            v=v*rsqrtf(sq/(4*H)+a.hc_eps);
            v=v*a.scales[lane<4?0:lane<8?1:2]+a.bases[lane];
        }
        float pre=__ppu_sgmdf(v)+a.pre_eps;
        if(Shifted && lane<4 && valid) a.new_pre[t*4+lane]=pre;
        if(lane>=4 && lane<8 && valid) a.new_post[t*4+lane-4]=__ppu_sgmdf(v)*a.post_scale;
        float c=__shfl_sync(0xffffffff,v,(lane%16)+8);
        float mx=c;
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));
        c=expf(c-mx);
        float sum=c+__shfl_xor_sync(0xffffffff,c,1);
        sum+=__shfl_xor_sync(0xffffffff,sum,2);
        c=c*__ppu_rcpf(sum)+a.sink_eps;
        float interleaved_inv=0.f;
        if constexpr(InterleaveNorm) {
            cute::cp_async_wait<0>(); __syncthreads();
            interleaved_inv=rsqrtf(usq/H+a.norm_eps);
        }
        auto normalize_rows=[&](int iter) {
            if(iter) {
                sum=c+__shfl_xor_sync(0xffffffff,c,1);
                sum+=__shfl_xor_sync(0xffffffff,sum,2);
                c=c*__ppu_rcpf(sum+a.sink_eps);
            }
        };
        auto normalize_columns=[&] {
            sum=c+__shfl_xor_sync(0xffffffff,c,4);
            sum+=__shfl_xor_sync(0xffffffff,sum,8);
            c=c*__ppu_rcpf(sum+a.sink_eps);
        };
        constexpr bool WidePrefetch=!Shifted && Warps==2 && (!LocalCompletion || S<=18);
        constexpr int NormTiles=Shifted ? 1 : WidePrefetch ? (H==4096 ? 8 : 7) : 4;
        constexpr int OverlapIters=Shifted ? 0 : (Iters<H/256 ? Iters : H/256);
        if constexpr(!Shifted) {
            if(valid) {
                usq=mix_normal_row<H,NormTiles>(
                    a.new_residual+(int64_t)t*4*H,norm_tile+warp*H,pre,lane,[&](int iter) {
                        if(iter<OverlapIters) {
                            normalize_rows(iter);
                            normalize_columns();
                        }
                    });
            }
        }
        for(int iter=OverlapIters;iter<Iters;++iter) {
            normalize_rows(iter);
            if constexpr(InterleaveNorm) {
                int h=iter*256+lane*8;
                uint4 input=*reinterpret_cast<const uint4*>(norm_tile+warp*H+h);
                uint4 weight=*reinterpret_cast<const uint4*>(norm_tile+4*H+h),output;
                const auto* uv=reinterpret_cast<const __ppu_bfloat16*>(&input);
                const auto* wv=reinterpret_cast<const __ppu_bfloat16*>(&weight);
                #pragma unroll
                for(int z=0;z<4;z+=2) {
                    const float2 u=DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(uv)[z/2]);
                    const float2 w=DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(wv)[z/2]);
                    const float w0=w.x*a.norm_scale,w1=w.y*a.norm_scale;
                    reinterpret_cast<__ppu_bfloat162*>(&output)[z/2]=DG_FLOATS2BF162_RN((u.x*interleaved_inv)*w0,(u.y*interleaved_inv)*w1);
                }
                normalize_columns();
                #pragma unroll
                for(int z=4;z<8;z+=2) {
                    const float2 u=DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(uv)[z/2]);
                    const float2 w=DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(wv)[z/2]);
                    const float w0=w.x*a.norm_scale,w1=w.y*a.norm_scale;
                    reinterpret_cast<__ppu_bfloat162*>(&output)[z/2]=DG_FLOATS2BF162_RN((u.x*interleaved_inv)*w0,(u.y*interleaved_inv)*w1);
                }
                token_amax=max(token_amax,store_norm<H,StoreBF16,StoreFP8,SFBlockM,1,PerTokenFP8,false,StoreFP4>(
                    a,&output,t,h,a.y+(int64_t)t*H+h,valid));
                if constexpr(PerTokenFP8)
                    *reinterpret_cast<uint4*>(norm_tile+warp*H+h)=output;
            } else {
                normalize_columns();
            }
        }
        if(lane<16 && valid) a.new_comb[t*16+lane]=c;
        if constexpr(!InterleaveNorm) {
            if constexpr(Shifted) {
                cute::cp_async_wait<0>(); __syncthreads();
            }
            float inv=rsqrtf(usq/H+a.norm_eps);
            const auto* weight=Shifted ? norm_tile+4*H : a.weight;
            auto store_normalized=[&](auto scale_tag) {
                constexpr bool UnitScale=decltype(scale_tag)::value;
                const auto store_tile_group=[&](int base) {
                    uint4 packed_weight[NormTiles];
                    #pragma unroll
                    for(int tile=0;tile<NormTiles;++tile)
                        packed_weight[tile]=CachedTiles && base/256+tile<CachedTiles ?
                            cached_weight[base/256+tile] :
                            *reinterpret_cast<const uint4*>(weight+base+tile*256+lane*8);
                    if constexpr(NormTiles>1 && !WidePrefetch) asm volatile("" ::: "memory");
                    #pragma unroll
                    for(int tile=0;tile<NormTiles;++tile) {
                        const int h=base+tile*256+lane*8;
                        const uint4 input=*reinterpret_cast<const uint4*>(norm_tile+warp*H+h);
                        uint4 output;
                        const auto* uv=reinterpret_cast<const __ppu_bfloat162*>(&input);
                        const auto* wv=reinterpret_cast<const __ppu_bfloat162*>(&packed_weight[tile]);
                        #pragma unroll
                        for(int z=0;z<4;++z) {
                            const float2 u=DG_BF1622FLOAT2(uv[z]);
                            const float2 w=DG_BF1622FLOAT2(wv[z]);
                            const float w0=UnitScale ? w.x : w.x*a.norm_scale;
                            const float w1=UnitScale ? w.y : w.y*a.norm_scale;
                            reinterpret_cast<__ppu_bfloat162*>(&output)[z]=DG_FLOATS2BF162_RN((u.x*inv)*w0,(u.y*inv)*w1);
                        }
                        token_amax=max(token_amax,store_norm<H,StoreBF16,StoreFP8,SFBlockM,1,PerTokenFP8,false,StoreFP4>(
                            a,&output,t,h,a.y+(int64_t)t*H+h,valid));
                        if constexpr(PerTokenFP8)
                            *reinterpret_cast<uint4*>(norm_tile+warp*H+h)=output;
                    }
                };
                if constexpr(Contiguous) {
                    #pragma unroll
                    for(int base=0;base<H;base+=256*NormTiles) store_tile_group(base);
                } else {
                    for(int base=0;(Shifted || valid) && base<H;base+=256*NormTiles) store_tile_group(base);
                }
            };
            if constexpr(!Shifted && H==7168 && StoreBF16 && !StoreFP8 && !StoreFP4) {
                if(a.norm_scale==1.f) store_normalized(std::true_type{});
                else store_normalized(std::false_type{});
            } else store_normalized(std::false_type{});
        }
        if constexpr(PerTokenFP8)
            store_token_fp8<H,32>(a,[&](int index) {
                return *reinterpret_cast<const uint4*>(norm_tile+warp*H+index*256+lane*8);
            },token_amax,t,valid);
        if constexpr(!Contiguous) __syncthreads();
    }
}

template<int H, int Window>
__device__ __forceinline__ void stage_normal_residual(
    __ppu_bfloat16* stage, const __ppu_bfloat16* residual, int pos, int lane) {
    if(lane==0) {
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16"
            "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
            :: "r"((void*)stage), "l"(residual),
               "r"(64), "r"(H/64), "r"(4), "r"(64), "r"(Window/64), "r"(4),
               "l"(uint64_t(128)), "l"(uint64_t(H*2)),
               "r"(0), "r"(pos/64), "r"(0), "r"(0));
    }
    cute::cp_async_fence();
}

template<int H, int Slots, int Keep, int AiWindow, class Step>
__device__ __forceinline__ float mix_normal_bf16_row(const __ppu_bfloat16* __restrict__ residual,
                                                __ppu_bfloat16* __restrict__ mixed, float pre, int lane, Step step,
                                                __ppu_bfloat16* stage, uint4* kept, const __ppu_bfloat16* next_row=nullptr) {
    constexpr int TileWidth=256;
    static_assert(Slots==1 || Slots==2);
    float weights[4];
    #pragma unroll
    for(int route=0;route<4;++route)
        weights[route]=__shfl_sync(0xffffffff,pre,route);
    float square_sum=0.f;
    if constexpr(Slots==1) {
        constexpr int Window=AiWindow;
        #pragma unroll (Keep ? H/Window : AiWindow==512 ? 8 : 1)
        for(int pos=0;pos<H;pos+=Window) {
            cute::cp_async_wait<0>();
            __syncwarp();
            uint4 input[Window/TileWidth][4];
            #pragma unroll
            for(int tile=0;tile<Window/TileWidth;++tile) {
                #pragma unroll
                for(int route=0;route<4;++route)
                    input[tile][route]=*reinterpret_cast<const uint4*>(stage+route*Window+tile*TileWidth+lane*8);
            }
            if(pos+Window<H) {
                __syncwarp();
                stage_normal_residual<H,Window>(stage,residual,pos+Window,lane);
            } else if(next_row) {
                __syncwarp();
                stage_normal_residual<H,Window>(stage,next_row,0,lane);
            }
            #pragma unroll
            for(int tile=0;tile<Window/TileWidth;++tile) {
                step(pos/TileWidth+tile);
                const uint4 packed=mix_normal_fragment(input[tile],weights,square_sum);
                const int piece=pos/TileWidth+tile;
                if(Keep && piece<Keep) kept[piece]=packed;
                else *reinterpret_cast<uint4*>(mixed+pos+tile*TileWidth+lane*8)=packed;
            }
        }
    } else {
        constexpr int Window=1024/Slots, StageSize=4*Window;
        for(int pos=0;pos<H;pos+=Window) {
            const int slot=(pos/Window)%Slots;
            if(pos+Window<H) cute::cp_async_wait<1>();
            else cute::cp_async_wait<0>();
            __syncwarp();
            #pragma unroll
            for(int tile=0;tile<Window/TileWidth;++tile) {
                uint4 input[4];
                #pragma unroll
                for(int route=0;route<4;++route)
                    input[route]=*reinterpret_cast<const uint4*>(stage+slot*StageSize+route*Window+tile*TileWidth+lane*8);
                step(pos/TileWidth+tile);
                const uint4 packed=mix_normal_fragment(input,weights,square_sum);
                *reinterpret_cast<uint4*>(mixed+pos+tile*TileWidth+lane*8)=packed;
            }
            if(pos+Slots*Window<H) {
                __syncwarp();
                stage_normal_residual<H,Window>(stage+slot*StageSize,residual,pos+Slots*Window,lane);
            }
        }
    }
    for(int offset=16;offset;offset/=2)
        square_sum+=__shfl_xor_sync(0xffffffff,square_sum,offset);
    return square_sum;
}

template<int S, int Iters, bool LocalCompletion, bool BalancedPersistent=false, int TaskSplits=2, bool TailShared=false>
__device__ void finish_normal_bf16(Args a, int mb, __ppu_bfloat16* norm_tile,
                                   int first_row, int row_limit, int tail_step=0) {
    static_assert(LocalCompletion != BalancedPersistent);
    constexpr int H=4096, Warps=2;
    constexpr bool Striped=LocalCompletion && (TailShared || (2*S/TaskSplits)>=12);
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    // Padded rows must still participate in CTA barriers.
    int remaining=a.tokens-mb*M;
    int rows=remaining<M ? ((remaining+Warps-1)&-Warps) : M;
    rows=BalancedPersistent ? row_limit : min(Striped ? remaining : rows,row_limit);
    const int step=TailShared && tail_step>0 ? tail_step : BalancedPersistent ? Warps : Striped ? 2*(S-int(TailShared))/TaskSplits : Warps;
    constexpr int CachedTiles=BalancedPersistent ? 8 : 0;
    uint4 cached_weight[CachedTiles ? CachedTiles : 1];
    if constexpr(CachedTiles) {
        #pragma unroll
        for(int tile=0;tile<CachedTiles;++tile)
            cached_weight[tile]=*reinterpret_cast<const uint4*>(a.weight+tile*256+lane*8);
    }
    for (int row=first_row+warp; row<rows; row+=step) {
        const int t=BalancedPersistent ? row : mb*M+row;
        const int partial_mb=BalancedPersistent ? t/M : mb;
        const int partial_row=BalancedPersistent ? t%M : row;
        const bool valid=Striped || BalancedPersistent || t<a.tokens;
        constexpr int MixSlots=Striped || BalancedPersistent ? 1 : 2;
        const auto* residual_row=a.new_residual+int64_t(t)*4*H;
        constexpr int AiWindow=TailShared && S>=9 ? 512 : 1024;
        auto* mix_stage=norm_tile+Warps*H+warp*4096;
        if(valid && (!BalancedPersistent || row==first_row+warp)) {
            constexpr int Window=AiWindow/MixSlots;
            #pragma unroll
            for(int slot=0;slot<MixSlots;++slot)
                stage_normal_residual<H,Window>(mix_stage+slot*4*Window,residual_row,slot*Window,lane);
        }
        constexpr bool EarlyPartials = S==12;
        float early[EarlyPartials ? S : 1];
        if constexpr(EarlyPartials) {
            const volatile float* source=a.partials+(int64_t)partial_mb*S*M*P+partial_row*P;
            #pragma unroll
            for(int split=0;split<S;++split)
                if(lane<26) early[split]=source[split*M*P+lane];
        }
        float v=0, sq=0, usq=0;
        const volatile float* p=a.partials+(int64_t)partial_mb*S*M*P+partial_row*P;
        if constexpr(EarlyPartials) {
            #pragma unroll
            for(int split=0;split<S;++split)
                if(lane<26) v+=early[split];
        } else {
            for(int split=0;split<S;split+=8) {
                float values[8];
                #pragma unroll
                for(int j=0;j<8;++j) if(lane<26 && (S%8==0 || split+j<S)) values[j]=p[(split+j)*M*P+lane];
                #pragma unroll
                for(int j=0;j<8;++j) if(lane<26 && (S%8==0 || split+j<S)) v+=values[j];
            }
        }
        sq=__shfl_sync(0xffffffff,v,24);
        if(lane>=24) v=0.f;
        if(lane<24) {
            v=v*rsqrtf(sq/(4*H)+a.hc_eps);
            v=v*a.scales[lane<4?0:lane<8?1:2]+a.bases[lane];
        }
        float pre=__ppu_sgmdf(v)+a.pre_eps;
        if(lane>=4 && lane<8 && valid) a.new_post[t*4+lane-4]=__ppu_sgmdf(v)*a.post_scale;
        float c=__shfl_sync(0xffffffff,v,(lane%16)+8);
        float mx=c;
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));
        c=expf(c-mx);
        float sum=c+__shfl_xor_sync(0xffffffff,c,1);
        sum+=__shfl_xor_sync(0xffffffff,sum,2);
        c=c*__ppu_rcpf(sum)+a.sink_eps;
        auto normalize_rows=[&](int iter) {
            if(iter) {
                sum=c+__shfl_xor_sync(0xffffffff,c,1);
                sum+=__shfl_xor_sync(0xffffffff,sum,2);
                c=c*__ppu_rcpf(sum+a.sink_eps);
            }
        };
        auto normalize_columns=[&] {
            sum=c+__shfl_xor_sync(0xffffffff,c,4);
            sum+=__shfl_xor_sync(0xffffffff,sum,8);
            c=c*__ppu_rcpf(sum+a.sink_eps);
        };
        constexpr int NormTiles=8;
        constexpr int Keep=LocalCompletion ? 0 : 8;
        uint4 kept[Keep ? Keep : 1];
        constexpr bool RunFirstColumn=AiWindow==512;
        constexpr int FirstIter=RunFirstColumn ? 1 : 0;
        constexpr int OverlapIters=Iters-FirstIter<H/256 ? Iters-FirstIter : H/256;
        if constexpr(RunFirstColumn) normalize_columns();
        if(valid) {
            usq=mix_normal_bf16_row<H,MixSlots,Keep,AiWindow>(
                residual_row,norm_tile+warp*H,pre,lane,[&](int iter) {
                    if constexpr(RunFirstColumn && Iters>H/256) {
                        normalize_rows(1);
                        normalize_columns();
                    } else if(iter<OverlapIters) {
                        normalize_rows(iter+FirstIter);
                        normalize_columns();
                    }
                },mix_stage,kept,
                BalancedPersistent && row+step<rows ? residual_row+int64_t(step)*4*H : nullptr);
        }
        for(int iter=OverlapIters+FirstIter;iter<Iters;++iter) {
            normalize_rows(iter);
            normalize_columns();
        }
        if(lane<16 && valid) a.new_comb[t*16+lane]=c;
        float inv=rsqrtf(usq/H+a.norm_eps);
        const auto* weight=a.weight;
        auto store_normalized=[&](auto scale_tag) {
            constexpr bool UnitScale=decltype(scale_tag)::value;
            #pragma unroll (Keep ? H/(256*NormTiles) : 1)
            for(int base=0;valid && base<H;base+=256*NormTiles) {
                uint4 packed_weight[NormTiles];
                #pragma unroll
                for(int tile=0;tile<NormTiles;++tile)
                    packed_weight[tile]=CachedTiles && base/256+tile<CachedTiles ?
                        cached_weight[base/256+tile] :
                        *reinterpret_cast<const uint4*>(weight+base+tile*256+lane*8);
                #pragma unroll
                for(int tile=0;tile<NormTiles;++tile) {
                    const int h=base+tile*256+lane*8;
                    const int piece=base/256+tile;
                    const uint4 input=Keep && piece<Keep ? kept[piece] :
                        *reinterpret_cast<const uint4*>(norm_tile+warp*H+h);
                    uint4 output;
                    const auto* uv=reinterpret_cast<const __ppu_bfloat162*>(&input);
                    const auto* wv=reinterpret_cast<const __ppu_bfloat162*>(&packed_weight[tile]);
                    #pragma unroll
                    for(int z=0;z<4;++z) {
                        const float2 u=DG_BF1622FLOAT2(uv[z]);
                        const float2 w=DG_BF1622FLOAT2(wv[z]);
                        const float w0=UnitScale ? w.x : w.x*a.norm_scale;
                        const float w1=UnitScale ? w.y : w.y*a.norm_scale;
                        reinterpret_cast<__ppu_bfloat162*>(&output)[z]=DG_FLOATS2BF162_RN((u.x*inv)*w0,(u.y*inv)*w1);
                    }
                    *reinterpret_cast<uint4*>(a.y+(int64_t)t*H+h)=output;
                }
            }
        };
        if constexpr(LocalCompletion) {
            if(a.norm_scale==1.f) store_normalized(std::true_type{});
            else store_normalized(std::false_type{});
        } else store_normalized(std::false_type{});
        if constexpr(!Striped && !BalancedPersistent) __syncthreads();
    }
}

}

#include <cutlass/arch/memory.h>
#include <cutlass/barrier.h>

namespace deep_gemm::mhc {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
template<int BCubeStride=1024>
__device__ __forceinline__ void manual_lifetime_addresses(
        void* smem, int ki, int* addr) {
    #pragma unroll
    for (int k=0;k<2;++k) {
        #pragma unroll
        for (int g=0;g<2;++g) {
            float* base = reinterpret_cast<float*>(smem)
                + BCubeStride*((ki+k)/4) + g*16*32 + ((ki+k)%4)*8;
            addr[k*2+g] = reinterpret_cast<uintptr_t>(base)/16;
        }
    }
}

// TSM operand waits rely on compiler scoreboarding.
__device__ __forceinline__ void manual_tf32_pair(float* d, const uint32_t* a,
                                                 void* smem, int ki) {
    int addr[4];
    manual_lifetime_addresses(smem, ki, addr);
    asm volatile(
        "{\n"
        ".reg .b32 b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {b0,b1,b2,b3}, [%24], %28, %29, %30;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {b4,b5,b6,b7}, [%25], %28, %29, %30;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {b8,b9,b10,b11}, [%26], %28, %29, %30;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {b12,b13,b14,b15}, [%27], %28, %29, %30;\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, {b0,b1,b2,b3}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, {b4,b5,b6,b7}, {%8,%9,%10,%11,%12,%13,%14,%15};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%20,%21,%22,%23}, {b8,b9,b10,b11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11,%12,%13,%14,%15}, {%20,%21,%22,%23}, {b12,b13,b14,b15}, {%8,%9,%10,%11,%12,%13,%14,%15};\n"
        "}\n"
        : "+&r"(d[0]), "+&r"(d[1]), "+&r"(d[2]), "+&r"(d[3]), "+&r"(d[4]), "+&r"(d[5]), "+&r"(d[6]), "+&r"(d[7]), "+&r"(d[8]), "+&r"(d[9]), "+&r"(d[10]), "+&r"(d[11]), "+&r"(d[12]), "+&r"(d[13]), "+&r"(d[14]), "+&r"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "l"(addr[0]), "l"(addr[1]), "l"(addr[2]), "l"(addr[3]), "r"(64), "r"(1), "r"(0)
        : "memory");
}

__device__ __forceinline__ void manual_lifetime_load(
        uint32_t* next, void* smem) {
    int addr[4];
    manual_lifetime_addresses(smem, 0, addr);
    asm volatile(
        "{\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%16], %20, %21, %22;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%4,%5,%6,%7}, [%17], %20, %21, %22;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%8,%9,%10,%11}, [%18], %20, %21, %22;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%12,%13,%14,%15}, [%19], %20, %21, %22;\n"
        "}\n"
        : "=&r"(next[0]), "=&r"(next[1]), "=&r"(next[2]), "=&r"(next[3]), "=&r"(next[4]), "=&r"(next[5]), "=&r"(next[6]), "=&r"(next[7]), "=&r"(next[8]), "=&r"(next[9]), "=&r"(next[10]), "=&r"(next[11]), "=&r"(next[12]), "=&r"(next[13]), "=&r"(next[14]), "=&r"(next[15])
        : "l"(addr[0]), "l"(addr[1]), "l"(addr[2]), "l"(addr[3]), "r"(64), "r"(1), "r"(0)
        : "memory");

}
__device__ __forceinline__ void manual_lifetime_advance(
        float* d, const uint32_t* a, const uint32_t* current,
        uint32_t* next, void* smem, int next_ki) {
    int addr[4];
    manual_lifetime_addresses(smem, next_ki, addr);
    asm volatile(
        "{\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%16,%17,%18,%19}, [%56], %60, %61, %62;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%20,%21,%22,%23}, [%57], %60, %61, %62;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%24,%25,%26,%27}, [%58], %60, %61, %62;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%28,%29,%30,%31}, [%59], %60, %61, %62;\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%32,%33,%34,%35}, {%40,%41,%42,%43}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11,%12,%13,%14,%15}, {%32,%33,%34,%35}, {%44,%45,%46,%47}, {%8,%9,%10,%11,%12,%13,%14,%15};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%36,%37,%38,%39}, {%48,%49,%50,%51}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11,%12,%13,%14,%15}, {%36,%37,%38,%39}, {%52,%53,%54,%55}, {%8,%9,%10,%11,%12,%13,%14,%15};\n"
        "}\n"
        : "+&r"(d[0]), "+&r"(d[1]), "+&r"(d[2]), "+&r"(d[3]), "+&r"(d[4]), "+&r"(d[5]), "+&r"(d[6]), "+&r"(d[7]), "+&r"(d[8]), "+&r"(d[9]), "+&r"(d[10]), "+&r"(d[11]), "+&r"(d[12]), "+&r"(d[13]), "+&r"(d[14]), "+&r"(d[15]), "=&r"(next[0]), "=&r"(next[1]), "=&r"(next[2]), "=&r"(next[3]), "=&r"(next[4]), "=&r"(next[5]), "=&r"(next[6]), "=&r"(next[7]), "=&r"(next[8]), "=&r"(next[9]), "=&r"(next[10]), "=&r"(next[11]), "=&r"(next[12]), "=&r"(next[13]), "=&r"(next[14]), "=&r"(next[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(current[0]), "r"(current[1]), "r"(current[2]), "r"(current[3]), "r"(current[4]), "r"(current[5]), "r"(current[6]), "r"(current[7]), "r"(current[8]), "r"(current[9]), "r"(current[10]), "r"(current[11]), "r"(current[12]), "r"(current[13]), "r"(current[14]), "r"(current[15]), "l"(addr[0]), "l"(addr[1]), "l"(addr[2]), "l"(addr[3]), "r"(64), "r"(1), "r"(0)
        : "memory");

}
__device__ __forceinline__ void manual_lifetime_drain(
        float* d, const uint32_t* a, const uint32_t* current) {
    asm volatile(
        "{\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, {%24,%25,%26,%27}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, {%28,%29,%30,%31}, {%8,%9,%10,%11,%12,%13,%14,%15};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%20,%21,%22,%23}, {%32,%33,%34,%35}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11,%12,%13,%14,%15}, {%20,%21,%22,%23}, {%36,%37,%38,%39}, {%8,%9,%10,%11,%12,%13,%14,%15};\n"
        "}\n"
        : "+&r"(d[0]), "+&r"(d[1]), "+&r"(d[2]), "+&r"(d[3]), "+&r"(d[4]), "+&r"(d[5]), "+&r"(d[6]), "+&r"(d[7]), "+&r"(d[8]), "+&r"(d[9]), "+&r"(d[10]), "+&r"(d[11]), "+&r"(d[12]), "+&r"(d[13]), "+&r"(d[14]), "+&r"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(current[0]), "r"(current[1]), "r"(current[2]), "r"(current[3]), "r"(current[4]), "r"(current[5]), "r"(current[6]), "r"(current[7]), "r"(current[8]), "r"(current[9]), "r"(current[10]), "r"(current[11]), "r"(current[12]), "r"(current[13]), "r"(current[14]), "r"(current[15])
        : "memory");

}

// N24 packet: [K0 N16:4 words, K0 N8:2 words, K1 N16:4 words, K1 N8:2 words].
// N8 D/C require the SDK float register constraints.
template<int BCubeStride=1024>
__device__ __forceinline__ void manual_lifetime_load_n24(
        uint32_t* next, void* smem, int ki=0) {
    int addr[4];
    manual_lifetime_addresses<BCubeStride>(smem, ki, addr);
    asm volatile(
        "{\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%12], %16, %17, %18;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x2.b16 {%4,%5}, [%13], %17, %17, %18;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%6,%7,%8,%9}, [%14], %16, %17, %18;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x2.b16 {%10,%11}, [%15], %17, %17, %18;\n"
        "}\n"
        : "=&r"(next[0]), "=&r"(next[1]), "=&r"(next[2]), "=&r"(next[3]), "=&r"(next[4]), "=&r"(next[5]), "=&r"(next[6]), "=&r"(next[7]), "=&r"(next[8]), "=&r"(next[9]), "=&r"(next[10]), "=&r"(next[11])
        : "l"(addr[0]), "l"(addr[1]), "l"(addr[2]), "l"(addr[3]), "r"(64), "r"(1), "r"(0)
        : "memory");
}
template<int BCubeStride=1024>
__device__ __forceinline__ void manual_lifetime_advance_n24(
        float* d, const uint32_t* a, const uint32_t* current,
        uint32_t* next, void* smem, int next_ki) {
    int addr[4];
    manual_lifetime_addresses<BCubeStride>(smem, next_ki, addr);
    asm volatile(
        "{\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%12,%13,%14,%15}, [%44], %48, %49, %50;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x2.b16 {%16,%17}, [%45], %49, %49, %50;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%18,%19,%20,%21}, [%46], %48, %49, %50;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x2.b16 {%22,%23}, [%47], %49, %49, %50;\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%24,%25,%26,%27}, {%32,%33,%34,%35}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11}, {%24,%25,%26,%27}, {%36,%37}, {%8,%9,%10,%11};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%28,%29,%30,%31}, {%38,%39,%40,%41}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11}, {%28,%29,%30,%31}, {%42,%43}, {%8,%9,%10,%11};\n"
        "}\n"
        : "+&r"(d[0]), "+&r"(d[1]), "+&r"(d[2]), "+&r"(d[3]), "+&r"(d[4]), "+&r"(d[5]), "+&r"(d[6]), "+&r"(d[7]), "+&f"(d[8]), "+&f"(d[9]), "+&f"(d[10]), "+&f"(d[11]), "=&r"(next[0]), "=&r"(next[1]), "=&r"(next[2]), "=&r"(next[3]), "=&r"(next[4]), "=&r"(next[5]), "=&r"(next[6]), "=&r"(next[7]), "=&r"(next[8]), "=&r"(next[9]), "=&r"(next[10]), "=&r"(next[11])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(current[0]), "r"(current[1]), "r"(current[2]), "r"(current[3]), "r"(current[4]), "r"(current[5]), "r"(current[6]), "r"(current[7]), "r"(current[8]), "r"(current[9]), "r"(current[10]), "r"(current[11]), "l"(addr[0]), "l"(addr[1]), "l"(addr[2]), "l"(addr[3]), "r"(64), "r"(1), "r"(0)
        : "memory");
}
__device__ __forceinline__ void manual_lifetime_drain_n24(
        float* d, const uint32_t* a, const uint32_t* current) {
    asm volatile(
        "{\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%12,%13,%14,%15}, {%20,%21,%22,%23}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%24,%25}, {%8,%9,%10,%11};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, {%26,%27,%28,%29}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11}, {%16,%17,%18,%19}, {%30,%31}, {%8,%9,%10,%11};\n"
        "}\n"
        : "+&r"(d[0]), "+&r"(d[1]), "+&r"(d[2]), "+&r"(d[3]), "+&r"(d[4]), "+&r"(d[5]), "+&r"(d[6]), "+&r"(d[7]), "+&f"(d[8]), "+&f"(d[9]), "+&f"(d[10]), "+&f"(d[11])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(current[0]), "r"(current[1]), "r"(current[2]), "r"(current[3]), "r"(current[4]), "r"(current[5]), "r"(current[6]), "r"(current[7]), "r"(current[8]), "r"(current[9]), "r"(current[10]), "r"(current[11])
        : "memory");
}

// One token per warp (32 lanes/token) epilogue for shifted local completion (16 <= S < 24).
// Stages full 5120-BF16 rows into SMEM, overlapping y_row loads with partial reduction.
template<int H, int S, int Iters, int TileM=32, bool TailRows=false,
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=true, int TaskSplits=1, bool StoreFP4=false>
__device__ __forceinline__ void single_ring_finish_shifted_token(Args a, void* scratch, uint32_t producer_task) {
    static_assert(H == 5120 && Iters == 20, "Shifted TokenFinish expects H=5120, Iters=20");
    static_assert(S >= 16 && S <= 40 && S % TaskSplits == 0, "Unsupported split count");
    constexpr int Threads = TileM * 2;
    constexpr int Warps = Threads / 32;
    constexpr int Rows = Warps;
    constexpr int TasksPerGroup = TileM / Rows;
    struct __align__(1024) TokenStorage {
        __ppu_bfloat16 weight[H];
        uint4 buf[Iters][Threads];
    };
    static_assert(sizeof(TokenStorage) <= (TileM == 64 ? 53248 : TileM == 16 ? 24576 : 32768), "TokenStorage exceeds SMEM budget");
    TokenStorage& storage = *reinterpret_cast<TokenStorage*>(scratch);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int tokens = a.tokens;
    auto* padding = reinterpret_cast<__ppu_bfloat16*>(a.partials + int64_t((tokens + 63) / 64) * S * 64 * P);

    // Non-finishing CTAs exit immediately before loading weights or polling group barriers.
    const int local_group = int(producer_task / S);
    const int local_first_task = local_group * TasksPerGroup + int(producer_task % S) / TaskSplits;
    const int local_end_task = TailRows ? min((tokens + Rows - 1) / Rows, (local_group + 1) * TasksPerGroup)
                                        : (local_group + 1) * TasksPerGroup;
    if (local_first_task >= local_end_task) return;

    // Stage BF16 RMSNorm weights asynchronously while waiting on group barrier.
    for (int pos = tid * 8; pos < H; pos += Threads * 8)
        primitives::cp_async_16(storage.weight + pos, a.weight + pos, true);
    cute::cp_async_fence();

    auto process_task = [&](int task, bool need_weight_sync) {
        const int t = task * Rows + warp;
        const int mb = t / 64, row = t % 64;
        const volatile float* p = a.partials + (int64_t)mb * S * M * P + row * P;
        const int h_lane = lane * 8;
        const bool valid = !TailRows || t < tokens;
        auto* y_row = a.y + (int64_t)t * H;
        if constexpr (TailRows) if (t >= tokens)
            y_row = padding + (t - tokens) * 5 * H + 4 * H;

        // Overlap all S partial loads with upfront y_row cp_async_16 staging.
        float vals[S];
        #pragma unroll
        for (int split = 0; split < S; ++split)
            if (lane < 26) vals[split] = p[split * M * P + lane];
        #pragma unroll
        for (int pack = 0; pack < Iters; ++pack)
            primitives::cp_async_16(&storage.buf[pack][tid], y_row + pack * 256 + h_lane, true);
        cute::cp_async_fence();
        float v = 0.f;
        #pragma unroll
        for (int split = 0; split < S; ++split)
            if (lane < 26) v += vals[split];

        const float sq = __shfl_sync(0xffffffff, v, 24);
        const float usq = __shfl_sync(0xffffffff, v, 25);
        if (lane >= 24) v = 0.f;
        if (lane < 24) {
            v = v * rsqrtf(fmaf(sq, 1.f / float(4 * H), a.hc_eps));
            v = v * a.scales[lane < 4 ? 0 : lane < 8 ? 1 : 2] + a.bases[lane];
        }
        const float gate = __ppu_sgmdf(v);
        if (lane < 4 && valid) a.new_pre[t * 4 + lane] = gate + a.pre_eps;
        if (lane >= 4 && lane < 8 && valid)
            a.new_post[t * 4 + lane - 4] = gate * a.post_scale;

        float c = __shfl_sync(0xffffffff, v, (lane % 16) + 8);
        float mx = c;
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        c = expf(c - mx);
        float sum = c + __shfl_xor_sync(0xffffffff, c, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        c = fmaf(c, __ppu_rcpf(sum), a.sink_eps);

        float inverse = rsqrtf(fmaf(usq, 1.f / float(H), a.norm_eps));
        asm volatile("" : "+f"(inverse));
        uint32_t token_amax = 0;

        // Single wait retires both weight (first task) and full y_row.
        cute::cp_async_wait<0>();
        if (need_weight_sync) __syncthreads();
        else __syncwarp();

        const float norm_scale = a.norm_scale;
        uint32_t sf_reg0 = 0, sf_reg1 = 0;
        const int lane_pair = lane >> 1;
        const int sf_src_lane = (lane & 1) << 4;
        #pragma unroll 4
        for (int iter = 0; iter < Iters; ++iter) {
            if (iter) {
                sum = c + __shfl_xor_sync(0xffffffff, c, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                c = c * __ppu_rcpf(sum + a.sink_eps);
            }
            const int h = iter * 256 + h_lane;
            const uint4 input = storage.buf[iter][tid];
            const uint4 w_packed = *reinterpret_cast<const uint4*>(storage.weight + h);
            uint4 output;
            const auto* uv = reinterpret_cast<const __ppu_bfloat162*>(&input);
            const auto* wv = reinterpret_cast<const __ppu_bfloat162*>(&w_packed);
            #pragma unroll
            for (int z = 0; z < 2; ++z) {
                const float2 u = DG_BF1622FLOAT2(uv[z]);
                const float2 w = DG_BF1622FLOAT2(wv[z]);
                reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                    DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                          __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
            }
            sum = c + __shfl_xor_sync(0xffffffff, c, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
            c = c * __ppu_rcpf(sum + a.sink_eps);
            #pragma unroll
            for (int z = 2; z < 4; ++z) {
                const float2 u = DG_BF1622FLOAT2(uv[z]);
                const float2 w = DG_BF1622FLOAT2(wv[z]);
                reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                    DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                          __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
            }
            if constexpr (StoreFP4 && (PerTokenFP8 || !StoreFP8)) {
                const uint32_t local_amax = bf16x8_amax_u16(output);
                if constexpr (PerTokenFP8) token_amax = max(token_amax, local_amax);
                uint32_t fp4_word, sf_word;
                quantize_mxfp4_word(output, local_amax, fp4_word, sf_word);
                if constexpr (StoreBF16) {
                    if (valid) *reinterpret_cast<uint4*>(y_row + h) = output;
                }
                if (valid) {
                    *reinterpret_cast<uint32_t*>(a.y_fp4 + int64_t(t) * (H / 2) + (h >> 1)) = fp4_word;
                }
                const uint32_t sf_src = __shfl_sync(0xffffffff, sf_word, sf_src_lane);
                if (iter < 16) sf_reg0 = (lane_pair == iter) ? sf_src : sf_reg0;
                else sf_reg1 = (lane_pair == (iter - 16)) ? sf_src : sf_reg1;
            } else {
                token_amax = max(token_amax, store_norm<H, StoreBF16, StoreFP8, SFBlockM, 1, PerTokenFP8, false, StoreFP4>(
                    a, &output, t, h, y_row + h, valid));
            }
            if constexpr (PerTokenFP8) storage.buf[iter][tid] = output;
        }

        if constexpr (StoreFP4 && (PerTokenFP8 || !StoreFP8)) {
            if (valid) {
                uint32_t* sf_dst = a.y_fp4_sf + int64_t(t) * (H / 128);
                sf_dst[lane] = sf_reg0;
                if (lane < 8) sf_dst[32 + lane] = sf_reg1;
            }
        }
        if (lane < 16 && valid) a.new_comb[t * 16 + lane] = c;
        if constexpr (PerTokenFP8) {
            store_token_fp8<H, 32, false>(a, [&](int index) {
                return storage.buf[index][tid];
            }, token_amax, t, valid);
        }
    };

    cutlass::Barrier::wait_eq(a.counters, tid, local_group, S);
    const int stride = S / TaskSplits;
    bool first = true;
    for (int task = local_first_task; task < local_end_task; task += stride) {
        process_task(task, first);
        first = false;
        if constexpr (S / TaskSplits < TasksPerGroup) __syncthreads();
    }
}

// Decoupled Mix + Norm epilogue for shifted local completion (TileM=32, TaskSplits=1, S>=24).
// Uses [group][split][32][25] Mix partials and coalesced [t][split] usq partials.
//   S >= 64:    CTAs 0..31 Norm (1 tok/CTA, SMEM weight + 4-slot ring); CTAs 32..63 Mix (1 tok/CTA, 2-warp reduce).
//   48 <= S<64: CTAs 0..31 Norm (1 tok/CTA); CTAs 32..47 Mix (2 tok/CTA).
//   39 <= S<48: CTAs 0..31 Norm (1 tok/CTA); CTAs 32..39 Mix (4 tok/CTA).
//   24 <= S<39: CTAs 0..15 Norm (1 tok/warp); CTAs 16..23 Mix (4 tok/CTA).
template<int H, int S, int Iters, bool TailRows=false,
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=true, bool CompactK=false, bool UsePhaseBarrier=false, bool StoreFP4=false>
__device__ __forceinline__ void single_ring_finish_shifted_decoupled(Args a, void* scratch, uint32_t producer_task, uint64_t phase_target=0) {
    static_assert(H == 5120 && Iters == 20 && S >= 24 && S <= (CompactK ? 160 : 80), "Decoupled finish expects H=5120, Iters=20");
    static_assert(!CompactK || S >= 39, "CompactK QuadStorage (20 KB) requires NormCTAs == 32 (16 KB)");
    constexpr int Threads = 64;
    constexpr int NormCTAs = (S >= 39) ? 32 : 16;
    constexpr int MixTokensPerCta = (S >= NormCTAs + 32) ? 1 : (S >= NormCTAs + 16) ? 2 : 4;
    constexpr int MixTasksPerGroup = 32 / MixTokensPerCta;
    constexpr int MixCTAs = (S - NormCTAs) < MixTasksPerGroup ? (S - NormCTAs) : MixTasksPerGroup;

    constexpr int PStride = 25;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tokens = a.tokens;
    const int64_t tokens_pad = int64_t((tokens + 63) / 64) * 64;
    const int local_group = int(producer_task / S);
    const int local_split = int(producer_task % S);

    if (local_split >= NormCTAs + MixCTAs) return;

    if (local_split < NormCTAs) {
        if constexpr (NormCTAs == 32) {
            // Norm worker: 1 token/CTA (64 threads, 10 packs), pre-barrier SMEM weight + 4-slot ring buffer (<= 16 KB).
            constexpr int Packs = H / (Threads * 8);
            constexpr int RingSlots = 4;
            const int t = local_group * 32 + local_split;
            if constexpr (TailRows) {
                if (t >= tokens) return;
            }
            struct __align__(1024) DecoupledNormStorage {
                __ppu_bfloat16 weight[H];          // 10,240 B (prefetched before barrier)
                uint4 buf[RingSlots][Threads];     //  4,096 B (4-stage async ring buffer)
                float warp_sum[2];
                uint32_t warp_amax[2];
            };
            static_assert(sizeof(DecoupledNormStorage) <= 16384, "DecoupledNormStorage exceeds 16 KB SMEM");
            auto& storage = *reinterpret_cast<DecoupledNormStorage*>(scratch);

            #pragma unroll
            for (int pack = 0; pack < Packs; ++pack)
                primitives::cp_async_16(storage.weight + pack * (Threads * 8) + tid * 8,
                                        a.weight + pack * (Threads * 8) + tid * 8, true);
            cute::cp_async_fence();

            if constexpr (UsePhaseBarrier) phase_barrier_wait_u64(a.counters, tid, local_group, phase_target);
            else cutlass::Barrier::wait_eq(a.counters, tid, local_group, S);

            auto* y_row = a.y + (int64_t)t * H;
            // Prefetch first 4 packs into ring buffer while reducing coalesced usq.
            #pragma unroll
            for (int pack = 0; pack < RingSlots; ++pack) {
                primitives::cp_async_16(&storage.buf[pack][tid], y_row + pack * (Threads * 8) + tid * 8, true);
                cute::cp_async_fence();
            }

            // Coalesced vectorized usq reduction: 100% contiguous [t][0..S-1]
            const volatile float* usq_ptr = a.partials + tokens_pad * S * PStride + int64_t(t) * S;
            float usq_local = 0.f;
            if constexpr (S % 4 == 0) {
                #pragma unroll
                for (int s = tid * 4; s < S; s += Threads * 4) {
                    const float4 v4 = *reinterpret_cast<const float4*>(const_cast<const float*>(usq_ptr + s));
                    usq_local += (v4.x + v4.y) + (v4.z + v4.w);
                }
            } else if constexpr (S % 2 == 0) {
                #pragma unroll
                for (int s = tid * 2; s < S; s += Threads * 2) {
                    const float2 v2 = *reinterpret_cast<const float2*>(const_cast<const float*>(usq_ptr + s));
                    usq_local += v2.x + v2.y;
                }
            } else {
                #pragma unroll
                for (int s = tid; s < S; s += Threads)
                    usq_local += usq_ptr[s];
            }

            #pragma unroll
            for (int shift = 16; shift >= 1; shift >>= 1)
                usq_local += __shfl_xor_sync(0xffffffff, usq_local, shift);
            if (lane == 0) storage.warp_sum[warp] = usq_local;
            cute::cp_async_wait<3>();
            __syncthreads();

            float inverse = rsqrtf(fmaf(storage.warp_sum[0] + storage.warp_sum[1], 1.f / float(H), a.norm_eps));
            asm volatile("" : "+f"(inverse));
            uint32_t token_amax = 0;
            uint4 norm_out[PerTokenFP8 ? Packs : 1];

            const float norm_scale = a.norm_scale;
            #pragma unroll
            for (int pack = 0; pack < Packs; ++pack) {
                if (pack > 0) {
                    if (pack <= Packs - RingSlots) cute::cp_async_wait<3>();
                    else if (pack == Packs - 3) cute::cp_async_wait<2>();
                    else if (pack == Packs - 2) cute::cp_async_wait<1>();
                    else cute::cp_async_wait<0>();
                }
                const int h = pack * (Threads * 8) + tid * 8;
                const uint4 u_vec = storage.buf[pack & 3][tid];
                if (pack + RingSlots < Packs) {
                    primitives::cp_async_16(&storage.buf[pack & 3][tid],
                        y_row + (pack + RingSlots) * (Threads * 8) + tid * 8, true);
                    cute::cp_async_fence();
                }
                const uint4 w_vec = *reinterpret_cast<const uint4*>(storage.weight + h);
                const auto* uv = reinterpret_cast<const __ppu_bfloat162*>(&u_vec);
                const auto* wv = reinterpret_cast<const __ppu_bfloat162*>(&w_vec);
                uint4 output;
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const float2 u = DG_BF1622FLOAT2(uv[z]);
                    const float2 w = DG_BF1622FLOAT2(wv[z]);
                    reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                        DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                              __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
                }
                if constexpr (PerTokenFP8) {
                    if constexpr (StoreBF16) {
                        tix::st_global_wt_v4(y_row + h, output);
                    }
                    const uint32_t local_amax = bf16x8_amax_u16(output);
                    if constexpr (StoreFP4) {
                        store_mxfp4_vec<H>(a, output, t, h, true, local_amax);
                    }
                    token_amax = max(token_amax, local_amax);
                    norm_out[pack] = output;
                } else if constexpr (StoreBF16 && !StoreFP8 && !StoreFP4) {
                    tix::st_global_wt_v4(y_row + h, output);
                } else if constexpr (!StoreFP8 && StoreFP4) {
                    if constexpr (StoreBF16) {
                        tix::st_global_wt_v4(y_row + h, output);
                    }
                    store_mxfp4_vec<H>(a, output, t, h, true, bf16x8_amax_u16(output));
                } else {
                    token_amax = max(token_amax, store_norm<H, StoreBF16, StoreFP8, SFBlockM, 1, PerTokenFP8, false, StoreFP4>(
                        a, &output, t, h, y_row + h, true));
                }
            }

            if constexpr (PerTokenFP8) {
                #pragma unroll
                for (int shift = 1; shift < 32; shift <<= 1)
                    token_amax = max(token_amax, __shfl_xor_sync(0xffffffff, token_amax, shift));
                if (lane == 0) storage.warp_amax[warp] = token_amax;
                __syncthreads();
                token_amax = max(storage.warp_amax[0], storage.warp_amax[1]);
                float scale, fp8_inv;
                compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(token_amax)), scale, fp8_inv);
                if (tid == 0)
                    reinterpret_cast<float*>(a.primary_sf)[int64_t(t) * a.sf_stride_token] = scale;
                uint8_t* dst = a.y_fp8 + int64_t(t) * H + tid * 8;
                #pragma unroll
                for (int pack = 0; pack < Packs; ++pack) {
                    const uint4 in = norm_out[pack];
                    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&in);
                    uint2 packed;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float2 lo = DG_BF1622FLOAT2(pairs[i * 2]);
                        const float2 hi = DG_BF1622FLOAT2(pairs[i * 2 + 1]);
                        reinterpret_cast<uint32_t*>(&packed)[i] = __hg_fp8x4_e4m3(
                            make_float4(lo.x * fp8_inv, lo.y * fp8_inv, hi.x * fp8_inv, hi.y * fp8_inv)).__x;
                    }
                    tix::st_global_wt_v2(dst + pack * (Threads * 8), packed);
                }
            }
        } else {
            // Norm worker: 1 token per warp (32 lanes/token, 20 packs in SMEM), zero Mix/Sinkhorn work
            constexpr int Packs = Iters;
            constexpr int SmemPacks = Packs;
            if constexpr (TailRows) {
                if (local_group * 32 + local_split * 2 >= tokens) return;
            }
            struct __align__(1024) DecoupledWarpNormStorage {
                __ppu_bfloat16 weight[H];          // 10 KB
                uint4 buf[SmemPacks][Threads];     // 20 KB
            };
            static_assert(sizeof(DecoupledWarpNormStorage) <= 32768, "DecoupledWarpNormStorage exceeds SMEM");
            auto& storage = *reinterpret_cast<DecoupledWarpNormStorage*>(scratch);

            #pragma unroll
            for (int pos = tid * 8; pos < H; pos += Threads * 8)
                primitives::cp_async_16(storage.weight + pos, a.weight + pos, true);
            cute::cp_async_fence();

            if constexpr (UsePhaseBarrier) phase_barrier_wait_u64(a.counters, tid, local_group, phase_target);
            else cutlass::Barrier::wait_eq(a.counters, tid, local_group, S);

            const int t = local_group * 32 + local_split * 2 + warp;
            const bool valid = !TailRows || t < tokens;
            const int safe_t = valid ? t : (tokens - 1);
            const volatile float* usq_ptr = a.partials + tokens_pad * S * PStride + int64_t(safe_t) * S;
            float usq = 0.f;
            #pragma unroll
            for (int s = lane; s < S; s += 32)
                usq += usq_ptr[s];

            auto* y_row = a.y + (int64_t)safe_t * H;
            // Pipeline 20 packs as 5 async groups of 4 packs so Norm starts after group 0 arrives.
            #pragma unroll
            for (int g = 0; g < 5; ++g) {
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    primitives::cp_async_16(&storage.buf[g * 4 + k][tid], y_row + (g * 4 + k) * 256 + lane * 8, valid);
                cute::cp_async_fence();
            }

            #pragma unroll
            for (int shift = 16; shift >= 1; shift >>= 1)
                usq += __shfl_xor_sync(0xffffffff, usq, shift);
            float inverse = rsqrtf(fmaf(usq, 1.f / float(H), a.norm_eps));
            asm volatile("" : "+f"(inverse));

            cute::cp_async_wait<4>();
            __syncthreads();

            uint32_t token_amax = 0;
            const float norm_scale = a.norm_scale;
            #pragma unroll
            for (int g = 0; g < 5; ++g) {
                if (g == 1) cute::cp_async_wait<3>();
                else if (g == 2) cute::cp_async_wait<2>();
                else if (g == 3) cute::cp_async_wait<1>();
                else if (g == 4) cute::cp_async_wait<0>();
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int pack = g * 4 + k;
                    const int h = pack * 256 + lane * 8;
                    const uint4 u_vec = storage.buf[pack][tid];
                    const uint4 w_vec = *reinterpret_cast<const uint4*>(storage.weight + h);
                    const auto* uv = reinterpret_cast<const __ppu_bfloat162*>(&u_vec);
                    const auto* wv = reinterpret_cast<const __ppu_bfloat162*>(&w_vec);
                    uint4 output;
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const float2 u = DG_BF1622FLOAT2(uv[z]);
                        const float2 w = DG_BF1622FLOAT2(wv[z]);
                        reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                            DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                                  __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
                    }
                    token_amax = max(token_amax, store_norm<H, StoreBF16, StoreFP8, SFBlockM, 1, PerTokenFP8, false, StoreFP4>(
                        a, &output, t, h, y_row + h, valid));
                    if constexpr (PerTokenFP8) storage.buf[pack][tid] = output;
                }
            }

            if constexpr (PerTokenFP8) {
                store_token_fp8<H, 32>(a, [&](int index) {
                    return storage.buf[index][tid];
                }, token_amax, t, valid);
            }
        }
        return;
    }

    // Mix worker: Sinkhorn + new_prev/post/comb in parallel with Norm workers (contiguous [t][split][25] partials).
    const int mix_id = local_split - NormCTAs;
    if constexpr (TailRows) {
        if (local_group * 32 + mix_id * MixTokensPerCta >= tokens) return;
    }
    if constexpr (UsePhaseBarrier) phase_barrier_wait_u64(a.counters, tid, local_group, phase_target);
    else cutlass::Barrier::wait_eq(a.counters, tid, local_group, S);

    if constexpr (MixTokensPerCta == 1) {
        // 1 token per CTA (2 warps/token): Warp 0 reduces [0, HalfS), Warp 1 reduces [HalfS, S).
        const int t = local_group * 32 + mix_id;
        if constexpr (TailRows) if (t >= tokens) return;
        const volatile float* p = a.partials + (int64_t(local_group) * S * 32 + mix_id) * PStride;
        constexpr int HalfS = S / 2;
        static_assert(S % 2 == 0, "Expected even S for 2-warp Mix");
        const volatile float* p_half = p + (warp ? HalfS : 0) * 32 * PStride;
        float v = 0.f;
        constexpr int Chunk = 20;
        float cur[Chunk];
        #pragma unroll
        for (int j = 0; j < Chunk; ++j)
            if (lane < 25 && j < HalfS) cur[j] = p_half[j * 32 * PStride + lane];
        #pragma unroll
        for (int base = 0; base < HalfS; base += Chunk) {
            float nxt[Chunk];
            if (base + Chunk < HalfS) {
                #pragma unroll
                for (int j = 0; j < Chunk; ++j)
                    if (lane < 25 && base + Chunk + j < HalfS) nxt[j] = p_half[(base + Chunk + j) * 32 * PStride + lane];
            }
            #pragma unroll
            for (int j = 0; j < Chunk; ++j)
                if (lane < 25 && base + j < HalfS) v += cur[j];
            if (base + Chunk < HalfS) {
                #pragma unroll
                for (int j = 0; j < Chunk; ++j) cur[j] = nxt[j];
            }
        }
        float* warp1_sum = reinterpret_cast<float*>(scratch);
        if (warp == 1 && lane < 25) warp1_sum[lane] = v;
        __syncthreads();
        if (warp == 1) return;
        if (lane < 25) v += warp1_sum[lane];
        const float sq = __shfl_sync(0xffffffff, v, 24);
        const float scale = rsqrtf(fmaf(sq, 1.f / float(4 * H), a.hc_eps));
        float c = fmaf(__shfl_sync(0xffffffff, v, lane < 16 ? lane + 8 : 0) * scale,
                       a.scales[2], a.bases[lane < 16 ? lane + 8 : 0]);
        if (lane < 8) {
            const float val = fmaf(v * scale, a.scales[lane >= 4], a.bases[lane]);
            const float sig = __ppu_sgmdf(val);
            if (lane < 4) a.new_pre[t * 4 + lane] = sig + a.pre_eps;
            else a.new_post[t * 4 + lane - 4] = sig * a.post_scale;
        }
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        c = expf(c - mx);
        float sum = c + __shfl_xor_sync(0xffffffff, c, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        c = fmaf(c, __ppu_rcpf(sum), a.sink_eps);
        sum = c + __shfl_xor_sync(0xffffffff, c, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 8);
        c = c * __ppu_rcpf(sum + a.sink_eps);
        #pragma unroll
        for (int iter = 1; iter < Iters; ++iter) {
            sum = c + __shfl_xor_sync(0xffffffff, c, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            c = c * __ppu_rcpf(sum + a.sink_eps);
            sum = c + __shfl_xor_sync(0xffffffff, c, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
            c = c * __ppu_rcpf(sum + a.sink_eps);
        }
        if (lane < 16) a.new_comb[t * 16 + lane] = c;
    } else if constexpr (MixTokensPerCta == 2) {
        // 1 token/warp (32 lanes/token), single pass
        const int t = local_group * 32 + mix_id * 2 + warp;
        if constexpr (TailRows) if (t >= tokens) return;
        const volatile float* p = a.partials + (int64_t(local_group) * S * 32 + mix_id * 2 + warp) * PStride;
        float v = 0.f;
        constexpr int Chunk = 20;
        float cur[Chunk];
        #pragma unroll
        for (int j = 0; j < Chunk; ++j)
            if (lane < 25 && j < S) cur[j] = p[j * 32 * PStride + lane];
        #pragma unroll
        for (int base = 0; base < S; base += Chunk) {
            float nxt[Chunk];
            if (base + Chunk < S) {
                #pragma unroll
                for (int j = 0; j < Chunk; ++j)
                    if (lane < 25 && base + Chunk + j < S) nxt[j] = p[(base + Chunk + j) * 32 * PStride + lane];
            }
            #pragma unroll
            for (int j = 0; j < Chunk; ++j)
                if (lane < 25 && base + j < S) v += cur[j];
            if (base + Chunk < S) {
                #pragma unroll
                for (int j = 0; j < Chunk; ++j) cur[j] = nxt[j];
            }
        }
        const float sq = __shfl_sync(0xffffffff, v, 24);
        const float scale = rsqrtf(fmaf(sq, 1.f / float(4 * H), a.hc_eps));
        float c = fmaf(__shfl_sync(0xffffffff, v, lane < 16 ? lane + 8 : 0) * scale,
                       a.scales[2], a.bases[lane < 16 ? lane + 8 : 0]);
        if (lane < 8) {
            const float val = fmaf(v * scale, a.scales[lane >= 4], a.bases[lane]);
            const float sig = __ppu_sgmdf(val);
            if (lane < 4) a.new_pre[t * 4 + lane] = sig + a.pre_eps;
            else a.new_post[t * 4 + lane - 4] = sig * a.post_scale;
        }
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        c = expf(c - mx);
        float sum = c + __shfl_xor_sync(0xffffffff, c, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        c = fmaf(c, __ppu_rcpf(sum), a.sink_eps);
        sum = c + __shfl_xor_sync(0xffffffff, c, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 8);
        c = c * __ppu_rcpf(sum + a.sink_eps);
        #pragma unroll
        for (int iter = 1; iter < Iters; ++iter) {
            sum = c + __shfl_xor_sync(0xffffffff, c, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            c = c * __ppu_rcpf(sum + a.sink_eps);
            sum = c + __shfl_xor_sync(0xffffffff, c, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
            c = c * __ppu_rcpf(sum + a.sink_eps);
        }
        if (lane < 16) a.new_comb[t * 16 + lane] = c;
    } else {
        // 2 tokens/warp (16 lanes/token, 4 tokens/CTA), contiguous [t][split][25]
        const int half_lane = lane & 15;
        const int half_base = lane & 16;
        for (int mt = mix_id; mt < MixTasksPerGroup; mt += MixCTAs) {
            const int t = local_group * 32 + mt * 4 + warp * 2 + (lane >> 4);
            const bool valid = !TailRows || t < tokens;
            const int safe_t = valid ? t : (tokens - 1);
            const volatile float* p = a.partials + (int64_t(safe_t / 32) * S * 32 + (safe_t % 32)) * PStride;
            float v0 = 0.f, v1 = 0.f;
            constexpr int MChunk = 16;
            #pragma unroll
            for (int base = 0; base < S; base += MChunk) {
                float b0[MChunk], b1[MChunk];
                #pragma unroll
                for (int j = 0; j < MChunk; ++j) {
                    if (base + j < S) {
                        b0[j] = p[(base + j) * 32 * PStride + half_lane];
                        if (half_lane < 9) b1[j] = p[(base + j) * 32 * PStride + 16 + half_lane];
                    }
                }
                #pragma unroll
                for (int j = 0; j < MChunk; ++j) {
                    if (base + j < S) {
                        v0 += b0[j];
                        if (half_lane < 9) v1 += b1[j];
                    }
                }
            }
            const float sq = __shfl_sync(0xffffffff, v1, half_base + 8);
            const float scale = rsqrtf(fmaf(sq, 1.f / float(4 * H), a.hc_eps));
            const float comb_lo = __shfl_sync(0xffffffff, v0, half_base + 8 + (half_lane & 7));
            const float comb_hi = __shfl_sync(0xffffffff, v1, half_base + (half_lane & 7));
            const float comb_raw = (half_lane < 8) ? comb_lo : comb_hi;
            float c = fmaf(comb_raw * scale, a.scales[2], a.bases[8 + half_lane]);
            if (valid && half_lane < 8) {
                const float val = fmaf(v0 * scale, a.scales[half_lane >= 4], a.bases[half_lane]);
                const float sig = __ppu_sgmdf(val);
                if (half_lane < 4) a.new_pre[t * 4 + half_lane] = sig + a.pre_eps;
                else a.new_post[t * 4 + half_lane - 4] = sig * a.post_scale;
            }
            float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            c = expf(c - mx);
            float sum = c + __shfl_xor_sync(0xffffffff, c, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            c = fmaf(c, __ppu_rcpf(sum), a.sink_eps);
            sum = c + __shfl_xor_sync(0xffffffff, c, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
            c = c * __ppu_rcpf(sum + a.sink_eps);
            #pragma unroll
            for (int iter = 1; iter < Iters; ++iter) {
                sum = c + __shfl_xor_sync(0xffffffff, c, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                c = c * __ppu_rcpf(sum + a.sink_eps);
                sum = c + __shfl_xor_sync(0xffffffff, c, 4);
                sum += __shfl_xor_sync(0xffffffff, sum, 8);
                c = c * __ppu_rcpf(sum + a.sink_eps);
            }
            if (valid) a.new_comb[t * 16 + half_lane] = c;
        }
    }
}

// One token per half-warp; Sinkhorn shuffles must not cross the boundary.
template<int H, int S, int Iters, bool LocalCompletion=false, int TileM=32, bool TailRows=false,
         bool TailTokens=false, bool VectorCoefficients=true,
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=false, bool Shifted=true, int TaskSplits=2, bool CompactK=false, bool PerGroupBarrier=false, bool UsePhaseBarrier=false, bool StoreFP4=false>
__device__ __forceinline__ void single_ring_finish(Args a, void* scratch, uint32_t producer_task, uint64_t phase_target=0) {
    if constexpr (Shifted && LocalCompletion && TileM == 32 && TaskSplits == 1 && S >= 24) {
        single_ring_finish_shifted_decoupled<H, S, Iters, TailRows, StoreBF16, StoreFP8, SFBlockM, PerTokenFP8, CompactK, UsePhaseBarrier, StoreFP4>(
            a, scratch, producer_task, phase_target);
        return;
    } else if constexpr (Shifted && LocalCompletion && S / TaskSplits >= 16) {
        single_ring_finish_shifted_token<H, S, Iters, TileM, TailRows, StoreBF16, StoreFP8, SFBlockM, PerTokenFP8, TaskSplits, StoreFP4>(
            a, scratch, producer_task);
        return;
    }
    static_assert(S>=4 && S<=160 && S%TaskSplits==0,"Unsupported split count");
    constexpr int Threads=TileM*2;
    constexpr int Rows=!Shifted && LocalCompletion && 2*S/TaskSplits>16 ? Threads/32 : TileM/8;
    constexpr bool OneTaskPerPair=S/TaskSplits==TileM/Rows;
    const int tokens=a.tokens;
    const int first_task=LocalCompletion ? (OneTaskPerPair ? int(producer_task/TaskSplits) :
        int(producer_task/S)*(TileM/Rows)+int(producer_task%S)/TaskSplits) : int(blockIdx.x);
    const int end_task=LocalCompletion && !OneTaskPerPair ?
        (TailRows ? min((tokens+Rows-1)/Rows,(int(producer_task/S)+1)*(TileM/Rows)) :
         (int(producer_task/S)+1)*(TileM/Rows)) :
        (LocalCompletion && !TailRows ? first_task+1 : (tokens+Rows-1)/Rows);
    if constexpr(Shifted && LocalCompletion) {
        if(first_task>=end_task) return;
    }
    constexpr int ExtraTokenSlots = (Shifted && PerTokenFP8) ? (TileM == 64 ? 8 : TileM == 32 ? 4 : 0) : 0;
    struct __align__(1024) Storage {
        float weight[H];
        uint4 input[4][2][Threads];
    };
    struct __align__(1024) StorageWithExtra {
        float weight[H];
        uint4 input[4][2][Threads];
        uint4 extra[ExtraTokenSlots ? ExtraTokenSlots : 1][Threads];
    };
    using FinishStorage = std::conditional_t<ExtraTokenSlots != 0, StorageWithExtra, Storage>;
    static_assert(!Shifted || sizeof(FinishStorage)<=(TileM==64 ? 53248 : TileM==16 ? 24576 : 32768),"FinishStorage exceeds SMEM");
    FinishStorage& storage=*reinterpret_cast<FinishStorage*>(scratch);
    const int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    auto* padding=reinterpret_cast<__ppu_bfloat16*>(a.partials+int64_t((tokens+63)/64)*S*64*P);
    if constexpr(Shifted) {
        auto* raw_weight=reinterpret_cast<__ppu_bfloat16*>(storage.weight);
        for(int pos=tid*8;pos<H;pos+=Threads*8)
            primitives::cp_async_16(raw_weight+pos,a.weight+pos,true);
        cute::cp_async_fence();cute::cp_async_wait<0>();__syncthreads();
        {
            uint4 packed_weight[H/(Threads*8)];
            #pragma unroll
            for(int pack=0;pack<H/(Threads*8);++pack)
                packed_weight[pack]=*reinterpret_cast<const uint4*>(raw_weight+(pack*Threads+tid)*8);
            __syncthreads();
            #pragma unroll
            for(int pack=0;pack<H/(Threads*8);++pack) {
                const auto* raw=reinterpret_cast<const __ppu_bfloat16*>(&packed_weight[pack]);
                float scaled[8];
                #pragma unroll
                for(int z=0;z<8;++z) scaled[z]=DG_BF162FLOAT(raw[z])*a.norm_scale;
                const int wi=(pack*Threads+tid)*8;
                float* dest=storage.weight+(wi^((wi>>3)&4));
                *reinterpret_cast<float4*>(dest)=*reinterpret_cast<float4*>(scaled);
                *reinterpret_cast<float4*>(storage.weight+((wi+4)^(((wi+4)>>3)&4)))=*reinterpret_cast<float4*>(scaled+4);
            }
        }
        __syncthreads();
    }
    if constexpr(LocalCompletion) {
        const int group=producer_task/S;
        cutlass::Barrier::wait_eq(a.counters,tid,group,S);
    } else if constexpr(!PerGroupBarrier) {
        cutlass::Barrier::wait_eq(a.counters,tid,0,((tokens+TileM-1)/TileM)*S);
    }
    const int single_groups=(tokens+TileM-1)/TileM;
    const int total_shifted_tasks=(tokens+Rows-1)/Rows;
    int last_ready_group=-1;
    if constexpr(!Shifted && H==4096 && Threads==64 && StoreBF16 && !StoreFP8 && !StoreFP4 &&
                 LocalCompletion && (2*S/TaskSplits)>=12 && (2*S/TaskSplits)<=22) {
        const int group=producer_task/S;
        const int first_row=group%2*TileM;
        finish_normal_bf16<S,Iters,true,false,TaskSplits>(
            a,group/2,reinterpret_cast<__ppu_bfloat16*>(scratch),
            first_row+2*(producer_task%S)/TaskSplits,first_row+TileM);
        return;
    }
    if constexpr(!Shifted && Threads==64 && StoreBF16 && !StoreFP8 && !StoreFP4 && !LocalCompletion) {
        const int pairs=(tokens+1)/2;
        const int begin=2*(int64_t(pairs)*blockIdx.x/gridDim.x);
        const int end=min(tokens,int(2*(int64_t(pairs)*(blockIdx.x+1)/gridDim.x)));
        if constexpr(H==4096)
            finish_normal_bf16<S,Iters,false,true>(
                a,0,reinterpret_cast<__ppu_bfloat16*>(scratch),begin,end);
        else
            finish<H,S,Iters,false,true,false,0,false,false,2,false,true>(
                a,0,reinterpret_cast<__ppu_bfloat16*>(scratch),begin,end);
        return;
    }
    for(int task=first_task;; ) {
        if constexpr(PerGroupBarrier && !LocalCompletion) {
            int& next_finish=*reinterpret_cast<int*>(&storage.input[0][0][0]);
            if(tid==0) next_finish=atomicAdd(a.counters+single_groups+2,1);
            __syncthreads();
            task=next_finish;
            __syncthreads();
            if(task>=total_shifted_tasks) break;
            const int finish_group=(task*Rows)/TileM;
            if(finish_group!=last_ready_group) {
                cutlass::Barrier::wait_eq(a.counters,tid,finish_group,S);
                last_ready_group=finish_group;
            }
        } else {
            if(task>=end_task) break;
        }
        if constexpr(!Shifted) {
            const int token=task*Rows;
            const int row=token%M;
            if constexpr(H==4096 && Threads==64 && StoreBF16 && !StoreFP8 && !StoreFP4 && !CompactK && LocalCompletion && S<=22) {
                finish_normal_bf16<S,Iters,true,false,TaskSplits>(
                    a,token/M,reinterpret_cast<__ppu_bfloat16*>(scratch),row,row+Rows);
            } else {
                finish<H,S,Iters,false,StoreBF16,StoreFP8,SFBlockM,PerTokenFP8,false,Threads/32,LocalCompletion,false,StoreFP4>(
                    a,token/M,reinterpret_cast<__ppu_bfloat16*>(scratch),row,row+Rows);
            }
        } else {
            const int t0=task*Rows+warp,t1=t0+Rows/2;
            const int mb=t0/64,row=t0%64;
            const volatile float* p=a.partials+(int64_t)mb*S*M*P+row*P;
            const int t=lane<16?t0:t1;
            const int h_lane=(lane%16)*8;
            auto* y_row=a.y+(int64_t)t*H;
            if constexpr(TailRows) if(t>=tokens)
                y_row=padding+(t-tokens)*5*H+4*H;
            constexpr bool BatchAllPartials = S <= 20;
            float values[BatchAllPartials ? S : 1][2];
            if constexpr(BatchAllPartials) {
                #pragma unroll
                for(int split=0;split<S;++split) if(lane<26) {
                    values[split][0]=p[split*M*P+lane];
                    values[split][1]=p[split*M*P+(Rows/2)*P+lane];
                }
            }
            #pragma unroll
            for(int pack=0;pack<4;++pack) {
                #pragma unroll
                for(int part=0;part<2;++part)
                    primitives::cp_async_16(&storage.input[pack][part][tid],
                        y_row+pack*256+h_lane+part*128,true);
                cute::cp_async_fence();
            }
            float v[2]={0,0},inv[2];
            if constexpr(BatchAllPartials) {
                #pragma unroll
                for(int split=0;split<S;++split) if(lane<26) {
                    v[0]+=values[split][0];v[1]+=values[split][1];
                }
            } else {
                for(int base=0;base<S;base+=8) {
                    float vals[8][2];
                    #pragma unroll
                    for(int j=0;j<8;++j) if(lane<26 && (S%8==0 || base+j<S)) {
                        vals[j][0]=p[(base+j)*M*P+lane];
                        vals[j][1]=p[(base+j)*M*P+(Rows/2)*P+lane];
                    }
                    #pragma unroll
                    for(int j=0;j<8;++j) if(lane<26 && (S%8==0 || base+j<S)) {
                        v[0]+=vals[j][0];v[1]+=vals[j][1];
                    }
                }
            }
            float half_coefficient_inverse=0.f,half_output_inverse=0.f;
            float coefficient_inverse0=0.f,coefficient_inverse1=0.f;
            if constexpr(VectorCoefficients) {
                const float sq0=__shfl_sync(0xffffffff,v[0],24);
                const float sq1=__shfl_sync(0xffffffff,v[1],24);
                const float usq0=__shfl_sync(0xffffffff,v[0],25);
                const float usq1=__shfl_sync(0xffffffff,v[1],25);
                const float sq=lane<16?sq0:sq1;
                const float usq=lane<16?usq0:usq1;
                half_coefficient_inverse=rsqrtf(sq/(4*H)+a.hc_eps);
                half_output_inverse=rsqrtf(usq/H+a.norm_eps);
                asm volatile("" : "+f"(half_coefficient_inverse), "+f"(half_output_inverse));
                coefficient_inverse0=__shfl_sync(0xffffffff,half_coefficient_inverse,0);
                coefficient_inverse1=__shfl_sync(0xffffffff,half_coefficient_inverse,16);
            }
            #pragma unroll
            for(int token=0;token<2;++token) {
                const float sq=VectorCoefficients?0.f:__shfl_sync(0xffffffff,v[token],24);
                const float usq=VectorCoefficients?0.f:__shfl_sync(0xffffffff,v[token],25);
                if(lane>=24) v[token]=0.f;
                if(lane<24) {
                    v[token]=v[token]*(VectorCoefficients?(token==0?coefficient_inverse0:coefficient_inverse1):rsqrtf(sq/(4*H)+a.hc_eps));
                    v[token]=v[token]*a.scales[lane<4?0:lane<8?1:2]+a.bases[lane];
                }
                if constexpr(!VectorCoefficients) {
                const int token_id=t0+token*(Rows/2);
                const float pre=__ppu_sgmdf(v[token])+a.pre_eps;
                if(lane<4 && (!TailTokens || token_id<tokens)) a.new_pre[token_id*4+lane]=pre;
                if(lane>=4 && lane<8 && (!TailTokens || token_id<tokens))
                    a.new_post[token_id*4+lane-4]=__ppu_sgmdf(v[token])*a.post_scale;
                }
                if constexpr(!VectorCoefficients) inv[token]=rsqrtf(usq/H+a.norm_eps);
            }
            if constexpr(VectorCoefficients) {
                const float gate1=__shfl_sync(0xffffffff,v[1],lane%16);
                const float logit=lane<16?v[0]:gate1;
                float gate=__ppu_sgmdf(logit);
                asm volatile("" : "+f"(gate));
                const int column=lane%16,token_id=t0+(lane/16)*(Rows/2);
                if(column<4 && (!TailTokens || token_id<tokens)) a.new_pre[token_id*4+column]=gate+a.pre_eps;
                if(column>=4 && column<8 && (!TailTokens || token_id<tokens))
                    a.new_post[token_id*4+column-4]=gate*a.post_scale;
            }
            const float c0=__shfl_sync(0xffffffff,v[0],(lane%16)+8);
            const float c1=__shfl_sync(0xffffffff,v[1],(lane%16)+8);
            float c=lane<16?c0:c1;
            float mx=c;
            mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
            mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));
            c=expf(c-mx);
            float sum=c+__shfl_xor_sync(0xffffffff,c,1);
            sum+=__shfl_xor_sync(0xffffffff,sum,2);
            // Keep consistent fused Sinkhorn rounding across BF16 and FP8 specializations.
            c=fmaf(c,__ppu_rcpf(sum),a.sink_eps);
            const float inverse=VectorCoefficients?half_output_inverse:(lane<16?inv[0]:inv[1]);
            uint32_t token_amax=0;
            constexpr int TokenRegisterVectors=H/128-8-ExtraTokenSlots;
            uint4 token_values[PerTokenFP8 ? TokenRegisterVectors : 1];
            Args output_args=a;
            if constexpr(StoreFP8 && !PerTokenFP8) {
                output_args.y_fp8+=int64_t(t)*H;
                output_args.primary_sf+=int64_t(t)*a.sf_stride_token;
                if constexpr(SFBlockM>0) {
                    const int row=t%SFBlockM;
                    const int64_t index=int64_t(t/SFBlockM)*((int64_t(SFBlockM)+127)&~int64_t(127))+
                        (row&~127)+(row&31)*4+((row>>5)&3);
                    output_args.shared_sf+=index;
                }
            }
            auto consume=[&](int iter) {
                if(iter) {
                    sum=c+__shfl_xor_sync(0xffffffff,c,1);
                    sum+=__shfl_xor_sync(0xffffffff,sum,2);
                    c=c*__ppu_rcpf(sum+a.sink_eps);
                }
                const int h=iter*256+h_lane;
                auto normalize=[&](int part) {
                    uint4 input=storage.input[iter&3][part][tid],output;
                    const auto* uv=reinterpret_cast<const __ppu_bfloat16*>(&input);
                    float scaled[8];
                    *reinterpret_cast<float4*>(scaled)=*reinterpret_cast<const float4*>(storage.weight+((h+part*128)^(((h+part*128)>>3)&4)));
                    *reinterpret_cast<float4*>(scaled+4)=*reinterpret_cast<const float4*>(storage.weight+((h+part*128+4)^(((h+part*128+4)>>3)&4)));
                    #pragma unroll
                    for(int z=0;z<8;z+=2) {
                        const float u0=DG_BF162FLOAT(uv[z]),u1=DG_BF162FLOAT(uv[z+1]);
                        reinterpret_cast<__ppu_bfloat162*>(&output)[z/2]=
                            DG_FLOATS2BF162_RN((u0*inverse)*scaled[z],(u1*inverse)*scaled[z+1]);
                    }
                    return output;
                };
                if constexpr(StoreFP8) {
                    uint4 normalized[2];
                    #pragma unroll
                    for(int part=0;part<2;++part) normalized[part]=normalize(part);
                    const bool row_valid=!TailRows || t<tokens;
                    token_amax=max(token_amax,store_norm<H,StoreBF16,true,SFBlockM,2,PerTokenFP8,!LocalCompletion,false>(
                        output_args,normalized,0,h_lane,y_row+h,row_valid));
                    if constexpr(StoreFP4) {
                        #pragma unroll
                        for(int part=0;part<2;++part)
                            store_mxfp4_vec<H>(a, normalized[part], t, h + part * 128, row_valid, bf16x8_amax_u16(normalized[part]));
                    }
                    if constexpr(PerTokenFP8) {
                        #pragma unroll
                        for(int part=0;part<2;++part) {
                            const int idx=iter*2+part;
                            if(idx<TokenRegisterVectors) token_values[idx]=normalized[part];
                            else if constexpr(ExtraTokenSlots>0) {
                                if(idx<TokenRegisterVectors+ExtraTokenSlots)
                                    storage.extra[idx-TokenRegisterVectors][tid]=normalized[part];
                                else
                                    storage.input[iter&3][part][tid]=normalized[part];
                            } else {
                                // Reuse drained input slots after their final reads.
                                storage.input[iter&3][part][tid]=normalized[part];
                            }
                        }
                    }
                    if constexpr(!PerTokenFP8) {
                        output_args.y_fp8+=256;
                        output_args.primary_sf+=2*a.sf_stride_word;
                        if constexpr(SFBlockM>0) output_args.shared_sf+=2*a.shared_sf_stride_word;
                    }
                    sum=c+__shfl_xor_sync(0xffffffff,c,4);
                    sum+=__shfl_xor_sync(0xffffffff,sum,8);
                    c=c*__ppu_rcpf(sum+a.sink_eps);
                } else {
                    #pragma unroll
                    for(int part=0;part<2;++part) {
                        const uint4 output=normalize(part);
                        store_norm<H,StoreBF16,false,SFBlockM,1,false,!LocalCompletion,false>(a,&output,t,h+part*128,
                            y_row+h+part*128,true);
                        if constexpr(StoreFP4) {
                            const bool row_valid=!TailRows || t<tokens;
                            store_mxfp4_vec<H>(a, output, t, h + part * 128, row_valid, bf16x8_amax_u16(output));
                        }
                        if(part==0) {
                            sum=c+__shfl_xor_sync(0xffffffff,c,4);
                            sum+=__shfl_xor_sync(0xffffffff,sum,8);
                            c=c*__ppu_rcpf(sum+a.sink_eps);
                        }
                    }
                }
            };
            if constexpr(StoreFP8) {
                #pragma unroll (PerTokenFP8 ? Iters : S>=80 ? 1 : 4)
                for(int iter=0;iter<Iters-4;++iter) {
                    cute::cp_async_wait<3>();consume(iter);
                    #pragma unroll
                    for(int part=0;part<2;++part)
                        primitives::cp_async_16(&storage.input[iter&3][part][tid],
                            y_row+(iter+4)*256+h_lane+part*128,true);
                    cute::cp_async_fence();
                }
            } else {
                for(int iter=0;iter<Iters-4;++iter) {
                    cute::cp_async_wait<3>();consume(iter);
                    #pragma unroll
                    for(int part=0;part<2;++part)
                        primitives::cp_async_16(&storage.input[iter&3][part][tid],
                            y_row+(iter+4)*256+h_lane+part*128,true);
                    cute::cp_async_fence();
                }
            }
            cute::cp_async_wait<3>();consume(Iters-4);
            cute::cp_async_wait<2>();consume(Iters-3);
            cute::cp_async_wait<1>();consume(Iters-2);
            cute::cp_async_wait<0>();consume(Iters-1);
            if constexpr(PerTokenFP8)
                store_token_fp8<H,16,!LocalCompletion>(a,[&](int index) {
                    if(index<TokenRegisterVectors) return token_values[index];
                    if constexpr(ExtraTokenSlots>0) {
                        if(index<TokenRegisterVectors+ExtraTokenSlots)
                            return storage.extra[index-TokenRegisterVectors][tid];
                    }
                    return storage.input[(index/2)&3][index&1][tid];
                },token_amax,t,!TailRows || t<tokens);
            if(!TailTokens || t<tokens) a.new_comb[t*16+lane%16]=c;
            __syncthreads();
        }
        if constexpr(LocalCompletion && !TailRows && S/TaskSplits>=TileM/Rows) break;
        if constexpr(!(PerGroupBarrier && !LocalCompletion)) {
            task+=LocalCompletion && !OneTaskPerPair ? S/TaskSplits : int(gridDim.x)*(LocalCompletion ? S/TaskSplits : 1);
        }
    }
}

__device__ __forceinline__ void manual_tf32_pair_n24(float* d, const uint32_t* a,
                                                   void* smem, int ki) {
    int addr[4];
    manual_lifetime_addresses(smem, ki, addr);
    asm volatile(
        "{\n"
        ".reg .b32 b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {b0,b1,b2,b3}, [%20], %24, %25, %26;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x2.b16 {b4,b5}, [%21], %25, %25, %26;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {b6,b7,b8,b9}, [%22], %24, %25, %26;\n"
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x2.b16 {b10,b11}, [%23], %25, %25, %26;\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%12,%13,%14,%15}, {b0,b1,b2,b3}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11}, {%12,%13,%14,%15}, {b4,b5}, {%8,%9,%10,%11};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, {b6,b7,b8,b9}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%8,%9,%10,%11}, {%16,%17,%18,%19}, {b10,b11}, {%8,%9,%10,%11};\n"
        "}\n"
        : "+&r"(d[0]), "+&r"(d[1]), "+&r"(d[2]), "+&r"(d[3]), "+&r"(d[4]), "+&r"(d[5]), "+&r"(d[6]), "+&r"(d[7]), "+&f"(d[8]), "+&f"(d[9]), "+&f"(d[10]), "+&f"(d[11])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "l"(addr[0]), "l"(addr[1]), "l"(addr[2]), "l"(addr[3]), "r"(64), "r"(1), "r"(0)
        : "memory");
}
#endif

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

__device__ __forceinline__ float2 prefill_bf162_to_float2(const __ppu_bfloat162 p) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(&p);
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

// Dedicated 4-warp (128-thread, 32 KB SMEM, 0-spill) Main kernel for shifted Mega-mHC prefill
// (H=5120, Iters=20, TileM=32, K=64). Stage 1 computes fused residual mix + pre-norm reduction
// via 2-token packed BF16 MMA with (p, p+4) bank-disjoint row pairing, followed by 128B-coalesced
// write-through (st.wt) readback for new_residual and y. Stage 2 splits K=64 across 2x2 M/K-warps
// for lossless BF16 hi+lo projection with next-tile bulk 2D AIU prefetch overlapped with route 3.
template<int H, int S, int Iters, bool TailRows>
__device__ __forceinline__ void ppu0015_mega_mhc_prefill_main_device(Args a) {
    static_assert(H == 5120 && Iters == 20 && S >= 1 && S <= 8,
                  "ppu0015_mega_mhc_prefill_main_device expects H=5120, Iters=20, 1<=S<=8");
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    using namespace primitives::tc02;
    constexpr int M = 32;
    constexpr int K = 64;
    constexpr int Threads = 128;
    constexpr int ASwizzle = 0; // 128B swizzle: (row & 7) * 8
    constexpr int TotalK = H / K; // 80
    constexpr int KQuot = TotalK / S;
    constexpr int KRem = TotalK % S;

    struct __align__(1024) Main32K64Storage {
        __ppu_bfloat16 weights[2][2 * 24 * K]; // 12,288 B (2 x 6,144 B, 1024B aligned)
        __ppu_bfloat16 inputs[4][M * K];       // 16,384 B (4 x 4,096 B, 1024B aligned)
        __ppu_bfloat16 x_scratch[M * K];       //  4,096 B (1024B aligned)
    };                                         // 32,768 B (8 CTAs/CU = 32 warps/CU)
    static_assert(sizeof(Main32K64Storage) == 32768, "Main32K64Storage must be 32 KB");
    __shared__ __align__(1024) Main32K64Storage storage;

    const __ppu_bfloat16* __restrict__ res_ptr = a.residual;
    const __ppu_bfloat16* __restrict__ x_ptr   = a.x;
    const __ppu_bfloat16* __restrict__ fn_ptr  = a.fn_bf16;
    __ppu_bfloat16* __restrict__ new_res_ptr   = a.new_residual;
    __ppu_bfloat16* __restrict__ y_ptr         = a.y;
    const int tokens = a.tokens;
    const int mb = int(blockIdx.x);
    const int split = int(blockIdx.y);
    const int begin = (KRem == 0) ? (split * KQuot)
        : ((split < KRem) ? (split * (KQuot + 1)) : (KRem * (KQuot + 1) + (split - KRem) * KQuot));
    const int end = begin + KQuot + ((KRem != 0 && split < KRem) ? 1 : 0);

    using primitives::ld_smem_v4;
    using primitives::st_smem_v4;
    auto smem_u32 = [](const void* ptr) -> uint32_t { return cute::cast_smem_ptr_to_uint(ptr); };
    auto bf2_u32 = [](float a0, float a1) -> uint32_t {
        const __ppu_bfloat162 p = DG_FLOATS2BF162_RN(a0, a1);
        return *reinterpret_cast<const uint32_t*>(&p);
    };
    auto sel4 = [](int idx, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) -> uint32_t {
        return (idx == 0) ? v0 : (idx == 1) ? v1 : (idx == 2) ? v2 : v3;
    };
    const int row_base = mb * M;
    const int rem_rows = TailRows ? min(M, tokens - row_base) : M;
    const auto* res_tile_ptr = res_ptr + int64_t(row_base) * (4 * H);
    const auto* x_tile_ptr   = x_ptr + int64_t(row_base) * H;
    auto load_res_all = [&](int k_col) { aiu_load_res_all_k64<H, M, K, ASwizzle>(storage.inputs[0], res_tile_ptr, rem_rows, k_col); };
    auto load_x = [&](int k_col) { aiu_load_x_k64<H, M, K, ASwizzle>(storage.x_scratch, x_tile_ptr, rem_rows, k_col); };
    auto load_b_pair = [&](__ppu_bfloat16* dest, int k_off) { aiu_load_fn_pair_k64<H, K, ASwizzle, false>(dest, fn_ptr, k_off); };

    // Prologue: launch initial bulk AIU loads from tid==32 (warp 1 queue) overlapped with packing TC-Mix coefficients.
    if (int(threadIdx.x) == 32) {
        load_res_all(begin * K);
        load_x(begin * K);
        load_b_pair(storage.weights[0], begin * K);
    }
    if ((int(threadIdx.x) >> 5) == 1) cute::cp_async_fence();

    uint32_t tc_b_hi[4], tc_b_lo[4];
    {
        const int warp = int(threadIdx.x) >> 5;
        const int lane = int(threadIdx.x) & 31;
        const int g = lane >> 2;
        const int s = lane & 3;
        #pragma unroll
        for (int pair_idx = 0; pair_idx < 4; ++pair_idx) {
            const int b_tok = mb * M + warp * 8 + pair_idx + (g >> 2) * 4;
            const int b_route = g & 3;
            float f0 = 0.f, f1 = 0.f;
            if (!TailRows || b_tok < tokens) {
                if (s == 0) {
                    f0 = a.post[int64_t(b_tok) * 4 + b_route];
                    f1 = a.comb[int64_t(b_tok) * 16 + 0 * 4 + b_route];
                } else if (s == 1) {
                    f0 = a.comb[int64_t(b_tok) * 16 + 1 * 4 + b_route];
                    f1 = a.comb[int64_t(b_tok) * 16 + 2 * 4 + b_route];
                } else if (s == 2) {
                    f0 = a.comb[int64_t(b_tok) * 16 + 3 * 4 + b_route];
                }
            }
            const __ppu_bfloat162 bh = DG_FLOATS2BF162_RN(f0, f1);
            const float2 bhf = DG_BF1622FLOAT2(bh);
            const __ppu_bfloat162 bl = DG_FLOATS2BF162_RN(f0 - bhf.x, f1 - bhf.y);
            tc_b_hi[pair_idx] = *reinterpret_cast<const uint32_t*>(&bh);
            tc_b_lo[pair_idx] = *reinterpret_cast<const uint32_t*>(&bl);
        }
    }

    float acc[8] = {}, acc_tail[8] = {}, sq_mat[8] = {}, usq[2] = {};

    #pragma unroll 1
    for (int kb = begin; kb < end; ++kb) {
        const int tid = int(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp == 1) cute::cp_async_wait<0>();
        asm volatile("ppu.bar.sync 1, 128;" ::: "memory");
        if (tid == 0) load_b_pair(storage.weights[1], H + kb * K);
        if (warp == 0) cute::cp_async_fence();

        // Stage 1: Lossless hi+lo m16n8k16 MMA Mix (r0..r3 only) with (p, p+4) bank-disjoint pairing.
        {
            const int g = lane >> 2;
            const int s = lane & 3;
            const uint32_t tc_src0_base = smem_u32((s == 0) ? storage.x_scratch : (s == 1) ? storage.inputs[1] : storage.inputs[3]);
            const uint32_t tc_src1_base = smem_u32((s == 0) ? storage.inputs[0] : storage.inputs[2]);
            const uint32_t tc_dst_even_base = smem_u32((s & 1) ? storage.inputs[2] : storage.inputs[0]);
            const uint32_t tc_dst_odd_base  = smem_u32((s & 1) ? storage.inputs[3] : storage.inputs[1]);
            const int dst_row0 = warp * 8 + (s >> 1) * 4;
            auto load_pair_smem = [&](int pidx, uint4& a0v, uint4& b0v, uint4& a1v, uint4& b1v) {
                const int r0 = warp * 8 + pidx;
                const int r1 = r0 + 4;
                const uint32_t off0 = uint32_t(r0 * K + ((g ^ (r0 & 7)) * 8)) * 2u;
                const uint32_t off1 = uint32_t(r1 * K + ((g ^ (r1 & 7)) * 8)) * 2u;
                a0v = ld_smem_v4(tc_src0_base + off0);
                b0v = ld_smem_v4(tc_src1_base + off0);
                a1v = ld_smem_v4(tc_src0_base + off1);
                b1v = ld_smem_v4(tc_src1_base + off1);
            };
            uint4 u0_a, u0_b, u1_a, u1_b;
            load_pair_smem(0, u0_a, u0_b, u1_a, u1_b);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t bh = sel4(p, tc_b_hi[0], tc_b_hi[1], tc_b_hi[2], tc_b_hi[3]);
                const uint32_t bl = sel4(p, tc_b_lo[0], tc_b_lo[1], tc_b_lo[2], tc_b_lo[3]);
                const uint32_t b0 = (g < 4) ? bh : 0u, b1 = (g < 4) ? 0u : bh;
                const uint32_t l0 = (g < 4) ? bl : 0u, l1 = (g < 4) ? 0u : bl;
                const uint32_t a00 = __byte_perm(u0_a.x, u0_b.x, 0x5410);
                const uint32_t a01 = __byte_perm(u0_a.x, u0_b.x, 0x7632);
                const uint32_t a02 = __byte_perm(u1_a.x, u1_b.x, 0x5410);
                const uint32_t a03 = __byte_perm(u1_a.x, u1_b.x, 0x7632);
                const uint32_t a10 = __byte_perm(u0_a.y, u0_b.y, 0x5410);
                const uint32_t a11 = __byte_perm(u0_a.y, u0_b.y, 0x7632);
                const uint32_t a12 = __byte_perm(u1_a.y, u1_b.y, 0x5410);
                const uint32_t a13 = __byte_perm(u1_a.y, u1_b.y, 0x7632);
                float d0=0.f,d1=0.f,d2=0.f,d3=0.f,e0=0.f,e1=0.f,e2=0.f,e3=0.f;
                primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a00, a01, a02, a03, b0, b1);
                primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a10, a11, a12, a13, b0, b1);
                primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a00, a01, a02, a03, l0, l1);
                primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a10, a11, a12, a13, l0, l1);
                const uint32_t a20 = __byte_perm(u0_a.z, u0_b.z, 0x5410);
                const uint32_t a21 = __byte_perm(u0_a.z, u0_b.z, 0x7632);
                const uint32_t a22 = __byte_perm(u1_a.z, u1_b.z, 0x5410);
                const uint32_t a23 = __byte_perm(u1_a.z, u1_b.z, 0x7632);
                const uint32_t a30 = __byte_perm(u0_a.w, u0_b.w, 0x5410);
                const uint32_t a31 = __byte_perm(u0_a.w, u0_b.w, 0x7632);
                const uint32_t a32 = __byte_perm(u1_a.w, u1_b.w, 0x5410);
                const uint32_t a33 = __byte_perm(u1_a.w, u1_b.w, 0x7632);
                if (p < 3) load_pair_smem(p + 1, u0_a, u0_b, u1_a, u1_b);
                const uint32_t oe0 = bf2_u32(d0, d2), oo0 = bf2_u32(d1, d3);
                const uint32_t oe1 = bf2_u32(e0, e2), oo1 = bf2_u32(e1, e3);
                d0=0.f;d1=0.f;d2=0.f;d3=0.f;e0=0.f;e1=0.f;e2=0.f;e3=0.f;
                primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a20, a21, a22, a23, b0, b1);
                primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a30, a31, a32, a33, b0, b1);
                primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a20, a21, a22, a23, l0, l1);
                primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a30, a31, a32, a33, l0, l1);
                const int dst_row = dst_row0 + p;
                const uint32_t dst_off = uint32_t(dst_row * K + ((g ^ (dst_row & 7)) * 8)) * 2u;
                st_smem_v4(tc_dst_even_base + dst_off, oe0, oe1, bf2_u32(d0, d2), bf2_u32(e0, e2));
                st_smem_v4(tc_dst_odd_base  + dst_off, oo0, oo1, bf2_u32(d1, d3), bf2_u32(e1, e3));
            }
            // Stage 1b: 128B-coalesced st.wt for new_residual + exact BF16-rounded pre-mix y & usq accumulation.
            __syncwarp();
            const int cw_row0 = warp * 8 + (lane >> 3);
            const int cw_g = lane & 7;
            #pragma unroll 1
            for (int rb = 0; rb < 2; ++rb) {
                const int row = cw_row0 + rb * 4;
                const int tok = mb * M + row;
                if (!TailRows || tok < tokens) {
                    const uint32_t smem_off = uint32_t(row * K + ((cw_g ^ (row & 7)) * 8)) * 2u;
                    __ppu_bfloat16* nr_base = new_res_ptr + int64_t(tok) * (4 * H) + kb * K + cw_g * 8;
                    const float4 pv = *reinterpret_cast<const float4*>(a.pre + int64_t(tok) * 4);
                    const uint4 r0 = ld_smem_v4(smem_u32(storage.inputs[0]) + smem_off);
                    const uint4 r1 = ld_smem_v4(smem_u32(storage.inputs[1]) + smem_off);
                    tix::st_global_wt_v4(nr_base, r0);
                    tix::st_global_wt_v4(nr_base + H, r1);
                    const uint4 r2 = ld_smem_v4(smem_u32(storage.inputs[2]) + smem_off);
                    const uint4 r3 = ld_smem_v4(smem_u32(storage.inputs[3]) + smem_off);
                    tix::st_global_wt_v4(nr_base + 2 * H, r2);
                    tix::st_global_wt_v4(nr_base + 3 * H, r3);
                    const auto* p0 = reinterpret_cast<const __ppu_bfloat162*>(&r0);
                    const auto* p1 = reinterpret_cast<const __ppu_bfloat162*>(&r1);
                    const auto* p2 = reinterpret_cast<const __ppu_bfloat162*>(&r2);
                    const auto* p3 = reinterpret_cast<const __ppu_bfloat162*>(&r3);
                    uint4 yu;
                    auto* yv = reinterpret_cast<__ppu_bfloat162*>(&yu);
                    float uu = usq[0];
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const float2 v0 = prefill_bf162_to_float2(p0[z]);
                        const float2 v1 = prefill_bf162_to_float2(p1[z]);
                        const float2 v2 = prefill_bf162_to_float2(p2[z]);
                        const float2 v3 = prefill_bf162_to_float2(p3[z]);
                        const float ux = fmaf(v3.x, pv.w, fmaf(v2.x, pv.z, fmaf(v1.x, pv.y, v0.x * pv.x)));
                        const float uy = fmaf(v3.y, pv.w, fmaf(v2.y, pv.z, fmaf(v1.y, pv.y, v0.y * pv.x)));
                        const __ppu_bfloat162 yb = DG_FLOATS2BF162_RN(ux, uy);
                        yv[z] = yb;
                        const float2 yf = prefill_bf162_to_float2(yb);
                        uu = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, uu));
                    }
                    usq[0] = usq[1];
                    usq[1] = uu;
                    __ppu_bfloat16* y_dst = y_ptr + int64_t(tok) * H + kb * K + cw_g * 8;
                    tix::st_global_wt_v4(y_dst, yu);
                } else {
                    const float tmp = usq[0];
                    usq[0] = usq[1];
                    usq[1] = tmp;
                }
            }
        }
        asm volatile("ppu.bar.sync 1, 128;" ::: "memory");

        // Stage 2: 2 M-warps x 2 K-warps (2 ki steps/warp) with next-tile bulk AIU prefetch overlapped with route 3.
        {
            const int mw = warp >> 1;
            const int kw = warp & 1;
            const int tile_id = lane >> 3, lr = lane & 7;
            const int a_row = mw * 16 + (tile_id & 1) * 8 + lr;
            const int a_swz = (a_row & 7) * 8;
            const int b16_n = (tile_id >> 1) * 8 + lr;
            const int b16_swz = (b16_n & 7) * 8;
            uint32_t next_a[2][4];
            #pragma unroll
            for (int route = 0; route < 4; ++route) {
                const __ppu_bfloat16* sA = storage.inputs[route];
                const __ppu_bfloat16* sB = storage.weights[route & 1];
                const __ppu_bfloat16* sB_lo = sB + 16 * K;
                const __ppu_bfloat16* sB_tail = sB + 32 * K;
                #pragma unroll
                for (int ki = 0; ki < 2; ++ki) {
                    const int k_base = (kw * 2 + ki) * 16;
                    const int a_col = (k_base + (tile_id >> 1) * 8) ^ a_swz;
                    const int b16_col = (k_base + (tile_id & 1) * 8) ^ b16_swz;
                    uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                    if (route == 3) {
                        a0 = next_a[ki][0]; a1 = next_a[ki][1]; a2 = next_a[ki][2]; a3 = next_a[ki][3];
                    } else {
                        primitives::ldsm_x4(sA + a_row * K + a_col, a0, a1, a2, a3);
                    }
                    primitives::ldsm_x4(sB + b16_n * K + b16_col, b0, b1, b2, b3);
                    primitives::mma_bf16_m16n16k16(sq_mat, a0, a1, a2, a3, a0, a2, a1, a3);
                    primitives::mma_bf16_m16n16k16(acc, a0, a1, a2, a3, b0, b1, b2, b3);
                    primitives::ldsm_x4(sB_lo + b16_n * K + b16_col, b0, b1, b2, b3);
                    primitives::mma_bf16_m16n16k16(acc, a0, a1, a2, a3, b0, b1, b2, b3);
                    primitives::ldsm_x4(sB_tail + b16_n * K + b16_col, b0, b1, b2, b3);
                    primitives::mma_bf16_m16n16k16(acc_tail, a0, a1, a2, a3, b0, b1, b2, b3);
                }
                if (route == 2) {
                    const __ppu_bfloat16* sA3 = storage.inputs[3];
                    #pragma unroll
                    for (int ki = 0; ki < 2; ++ki) {
                        const int a_col = ((kw * 2 + ki) * 16 + (tile_id >> 1) * 8) ^ a_swz;
                        primitives::ldsm_x4(sA3 + a_row * K + a_col, next_a[ki][0], next_a[ki][1], next_a[ki][2], next_a[ki][3]);
                    }
                }
                if (route < 3) {
                    if (warp == 0) cute::cp_async_wait<0>();
                    asm volatile("ppu.bar.sync 1, 128;" ::: "memory");
                    if (route < 2) {
                        if (tid == 0) load_b_pair(storage.weights[route & 1], (route + 2) * H + kb * K);
                        if (warp == 0) cute::cp_async_fence();
                    } else if (kb + 1 < end) {
                        if (tid == 32) {
                            load_res_all((kb + 1) * K);
                            load_x((kb + 1) * K);
                            load_b_pair(storage.weights[0], (kb + 1) * K);
                        }
                        if (warp == 1) cute::cp_async_fence();
                    }
                }
            }
        }
    } // end kb

    // Epilogue: reduce kw=0 and kw=1 via dead SMEM overlay and write per-split partials.
    __syncthreads();
    {
        const int tid = int(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int mw = warp >> 1;
        const int kw = warp & 1;
        auto* red = reinterpret_cast<float (*)[M][25]>(&storage); // 2 * 32 * 25 * 4 = 6,400 B <= 32 KB
        const int g = lane >> 2;
        const int s = lane & 3;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = mw * 16 + (i & 1) * 8 + g;
            const int c = (i >> 1) * 8 + s * 2;
            red[kw][row][c]     = acc[i * 2];
            red[kw][row][c + 1] = acc[i * 2 + 1];
        }
        red[kw][mw * 16 + g][16 + s * 2]         = acc_tail[0] + acc_tail[4];
        red[kw][mw * 16 + g][16 + s * 2 + 1]     = acc_tail[1] + acc_tail[5];
        red[kw][mw * 16 + 8 + g][16 + s * 2]     = acc_tail[2] + acc_tail[6];
        red[kw][mw * 16 + 8 + g][16 + s * 2 + 1] = acc_tail[3] + acc_tail[7];
        if (s == (g >> 1)) {
            red[kw][mw * 16 + g][24]     = (g & 1) ? sq_mat[1] : sq_mat[0];
            red[kw][mw * 16 + 8 + g][24] = (g & 1) ? sq_mat[7] : sq_mat[6];
        }
        float* p = a.partials + (int64_t(mb >> 1) * S * 64 + split * 64 + (mb & 1) * M) * P;
        #pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            float uu = usq[rb];
            uu += __shfl_xor_sync(0xffffffff, uu, 1);
            uu += __shfl_xor_sync(0xffffffff, uu, 2);
            uu += __shfl_xor_sync(0xffffffff, uu, 4);
            if ((lane & 7) == 0) {
                const int row = warp * 8 + (lane >> 3) + rb * 4;
                p[row * P + 25] = uu;
            }
        }
        __syncthreads();
        for (int idx = tid; idx < M * 25; idx += Threads) {
            const int r = idx / 25;
            const int c = idx % 25;
            p[r * P + c] = red[0][r][c] + red[1][r][c];
        }
    }
#endif
}


template<int H, int S, int Iters, bool TailRows,
         bool StoreBF16, bool StoreFP8, int SFBlockM, bool PerTokenFP8, bool StoreFP4=false>
__device__ __forceinline__ void ppu0015_mega_mhc_prefill_finish_device(Args a) {
    static_assert(H == 5120 && Iters == 20, "ppu0015_mega_mhc_prefill_finish_device expects H=5120, Iters=20");
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    if constexpr (StoreFP8 && PerTokenFP8 && StoreFP4) {
        constexpr int Threads = 256;
        constexpr int TokensPerCta = 8;
        constexpr int RegVectors = 14;
        constexpr int ExtraSlots = Iters - RegVectors; // 6
        struct __align__(1024) PrefillFinishTripleStorage {
            float weight[H];                          // 20,480 B (pre-scaled, bank-swizzled)
            uint4 input[4][Threads];                  // 16,384 B (4-stage ring x 256 threads)
            uint4 extra[ExtraSlots][Threads];         // 24,576 B (6 spilled output vectors)
            uint16_t sf[TokensPerCta][H / 32];        //  2,560 B (single-buffer MXFP4 biased_exp)
        };                                            // 64,000 B (64,512 aligned) <= 65,536 B
        static_assert(sizeof(PrefillFinishTripleStorage) <= 65536, "PrefillFinishTripleStorage exceeds 64 KB");
        __shared__ __align__(1024) PrefillFinishTripleStorage fst;

        const int tid = int(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int group_in_iter = lane >> 2;
        const int h_lane = lane * 8;
        const int tokens = a.tokens;
        const float sink_eps = a.sink_eps;
        __ppu_bfloat16* __restrict__ y_base = a.y;
        uint8_t* __restrict__ y_fp8_base = a.y_fp8;
        uint8_t* __restrict__ y_fp4_base = a.y_fp4;
        uint16_t* sf_ptr = &fst.sf[warp][group_in_iter];
        const uint16_t* sf_row = fst.sf[warp];

        for (int pos = tid * 4; pos < H; pos += Threads * 4) {
            primitives::cp_async_16(fst.weight + pos, a.weight_scaled + pos, true);
        }
        cute::cp_async_fence();
        cute::cp_async_wait<0>();
        __syncthreads();

        const int total_tasks = (tokens + TokensPerCta - 1) / TokensPerCta;
        auto prefetch4 = [&](int t_next) {
            const bool v_next = !TailRows || t_next < tokens;
            const int safe_next = v_next ? t_next : (tokens - 1);
            const auto* ys = y_base + int64_t(safe_next) * H + h_lane;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                primitives::cp_async_16(&fst.input[it][tid], ys + it * 256, v_next);
                cute::cp_async_fence();
            }
        };
        auto write_fp8_fp4_vec = [&](int iter, uint8_t* fp8_dst, uint8_t* fp4_dst,
                                     uint4 v, float inv) {
            const uint32_t biased_exp = sf_ptr[iter * 8];
            const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&v);
            const float2 f0 = prefill_bf162_to_float2(pairs[0]);
            const float2 f1 = prefill_bf162_to_float2(pairs[1]);
            const float2 f2 = prefill_bf162_to_float2(pairs[2]);
            const float2 f3 = prefill_bf162_to_float2(pairs[3]);
            uint2 packed;
            packed.x = __hg_fp8x4_e4m3(make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv)).__x;
            packed.y = __hg_fp8x4_e4m3(make_float4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv)).__x;
            tix::st_global_cs_v2(fp8_dst, packed);
            const float scale_f32 = __uint_as_float((254u - biased_exp) << 23);
            const uint32_t fp4_word = tix::cvt_rte_fp4x8_f32_packed(
                f0.x * scale_f32, f0.y * scale_f32, f1.x * scale_f32, f1.y * scale_f32,
                f2.x * scale_f32, f2.y * scale_f32, f3.x * scale_f32, f3.y * scale_f32);
            tix::st_global_cs_u32(fp4_dst, fp4_word);
        };

        uint4 token_values[RegVectors];
        bool has_prev = false;
        uint8_t* prev_fp8_dst = nullptr;
        uint8_t* prev_fp4_dst = nullptr;
        float prev_inv = 0.f;

        if (int(blockIdx.x) < total_tasks) prefetch4(int(blockIdx.x) * TokensPerCta + warp);

        for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x)) {
            const int t = task * TokensPerCta + warp;
            const bool valid = !TailRows || t < tokens;
            const int safe_t = valid ? t : (tokens - 1);
            const int mb64 = safe_t / 64;
            const int row64 = safe_t & 63;
            const float* p_tok = a.partials + (int64_t(mb64) * S * 64 + row64) * P;
            auto* y_row = y_base + int64_t(safe_t) * H + h_lane;

            float v = 0.f;
            float vals[S];
            #pragma unroll
            for (int sp = 0; sp < S; ++sp) {
                if (lane < 26) vals[sp] = p_tok[sp * 64 * P + lane];
            }
            #pragma unroll
            for (int sp = 0; sp < S; ++sp) {
                if (lane < 26) v += vals[sp];
            }

            const float sq = __shfl_sync(0xffffffff, v, 24);
            const float usq = __shfl_sync(0xffffffff, v, 25);
            const float coeff_inv = rsqrtf(sq / float(4 * H) + a.hc_eps);
            float norm_inv = rsqrtf(usq / float(H) + a.norm_eps);
            asm volatile("" : "+f"(norm_inv));

            float v_scaled = 0.f;
            if (lane < 24) {
                v_scaled = fmaf(v * coeff_inv, a.scales[lane < 4 ? 0 : lane < 8 ? 1 : 2], a.bases[lane]);
            }
            if (lane < 8 && valid) {
                const float sig = __ppu_sgmdf(v_scaled);
                if (lane < 4) a.new_pre[t * 4 + lane] = sig + a.pre_eps;
                else a.new_post[t * 4 + lane - 4] = sig * a.post_scale;
            }

            float c = __shfl_sync(0xffffffff, v_scaled, (lane & 15) + 8);
            float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2, 16));
            c = expf(c - mx);
            float sum = c + __shfl_xor_sync(0xffffffff, c, 1, 16);
            sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
            c = fmaf(c, __ppu_rcpf(sum), sink_eps);

            uint32_t token_amax_u = 0u;
            auto consume = [&](int iter) {
                if (iter > 0) {
                    sum = c + __shfl_xor_sync(0xffffffff, c, 1, 16);
                    sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
                    c = c * __ppu_rcpf(sum + sink_eps);
                }
                if (has_prev) {
                    const uint4 old_v = (iter < RegVectors) ? token_values[iter] : fst.extra[iter - RegVectors][tid];
                    write_fp8_fp4_vec(iter, prev_fp8_dst + iter * 256, prev_fp4_dst + iter * 128,
                                      old_v, prev_inv);
                }
                const int h = iter * 256 + h_lane;
                const uint4 input = fst.input[iter & 3][tid];
                const int swz = (h >> 3) & 4;
                const float4 w0 = *reinterpret_cast<const float4*>(fst.weight + (h ^ swz));
                const float4 w1 = *reinterpret_cast<const float4*>(fst.weight + ((h + 4) ^ swz));
                const auto* uv = reinterpret_cast<const __ppu_bfloat162*>(&input);
                const float2 u0 = prefill_bf162_to_float2(uv[0]);
                const float2 u1 = prefill_bf162_to_float2(uv[1]);
                const float2 u2 = prefill_bf162_to_float2(uv[2]);
                const float2 u3 = prefill_bf162_to_float2(uv[3]);
                uint4 output;
                auto* ov = reinterpret_cast<__ppu_bfloat162*>(&output);
                ov[0] = DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u0.x, norm_inv), w0.x), __fmul_rn(__fmul_rn(u0.y, norm_inv), w0.y));
                ov[1] = DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u1.x, norm_inv), w0.z), __fmul_rn(__fmul_rn(u1.y, norm_inv), w0.w));
                ov[2] = DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u2.x, norm_inv), w1.x), __fmul_rn(__fmul_rn(u2.y, norm_inv), w1.y));
                ov[3] = DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u3.x, norm_inv), w1.z), __fmul_rn(__fmul_rn(u3.y, norm_inv), w1.w));
                if constexpr (StoreBF16) {
                    if (valid) {
                        tix::st_global_cs_v4(y_row + iter * 256, output);
                    }
                }
                const uint32_t local_amax = bf16x8_amax_u16(output);
                token_amax_u = max(token_amax_u, local_amax);
                const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                if ((lane & 3) == 0) {
                    sf_ptr[iter * 8] = static_cast<uint16_t>(biased_exp);
                }

                if (iter < RegVectors) token_values[iter] = output;
                else fst.extra[iter - RegVectors][tid] = output;

                sum = c + __shfl_xor_sync(0xffffffff, c, 4, 16);
                sum += __shfl_xor_sync(0xffffffff, sum, 8, 16);
                c = c * __ppu_rcpf(sum + sink_eps);
            };

            #pragma unroll
            for (int iter = 0; iter < Iters - 4; ++iter) {
                cute::cp_async_wait<3>();
                consume(iter);
                primitives::cp_async_16(&fst.input[iter & 3][tid], y_row + (iter + 4) * 256, valid);
                cute::cp_async_fence();
            }
            cute::cp_async_wait<3>(); consume(Iters - 4);
            cute::cp_async_wait<2>(); consume(Iters - 3);
            cute::cp_async_wait<1>(); consume(Iters - 2);
            cute::cp_async_wait<0>(); consume(Iters - 1);

            if (task + int(gridDim.x) < total_tasks) {
                prefetch4((task + int(gridDim.x)) * TokensPerCta + warp);
            }

            if (valid) {
                __syncwarp();
                uint32_t* sf_dst = a.y_fp4_sf + int64_t(t) * (H / 128);
                auto pack_sf4 = [&](int idx) -> uint32_t {
                    const uint2 e = *reinterpret_cast<const uint2*>(sf_row + idx * 4);
                    return __byte_perm(e.x, e.y, 0x6420);
                };
                const uint32_t sf_w0 = pack_sf4(lane);
                tix::st_global_cs_u32(sf_dst + lane, sf_w0);
                if (lane < 8) {
                    const uint32_t sf_w1 = pack_sf4(32 + lane);
                    tix::st_global_cs_u32(sf_dst + 32 + lane, sf_w1);
                }
                #pragma unroll
                for (int shift = 1; shift < 32; shift <<= 1) {
                    token_amax_u = max(token_amax_u, __shfl_xor_sync(0xffffffff, token_amax_u, shift));
                }
                float scale;
                compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(static_cast<uint16_t>(token_amax_u))), scale, prev_inv);
                if (lane == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t) * a.sf_stride_token] = scale;
                prev_fp8_dst = y_fp8_base + int64_t(t) * H + h_lane;
                prev_fp4_dst = y_fp4_base + int64_t(t) * (H / 2) + (h_lane >> 1);
                has_prev = true;
                if (lane < 16) a.new_comb[t * 16 + lane] = c;
            } else {
                has_prev = false;
            }
        }
        if (has_prev) {
            #pragma unroll
            for (int iter = 0; iter < Iters; ++iter) {
                const uint4 old_v = (iter < RegVectors) ? token_values[iter] : fst.extra[iter - RegVectors][tid];
                write_fp8_fp4_vec(iter, prev_fp8_dst + iter * 256, prev_fp4_dst + iter * 128,
                                  old_v, prev_inv);
            }
        }
        return;
    }

    if constexpr (StoreFP8 && PerTokenFP8) {
        constexpr int Threads = 128;
        constexpr int TokensPerCta = 4;
        constexpr int RegVectors = 18;
        constexpr int ExtraSlots = Iters - RegVectors; // 2
        struct __align__(1024) PrefillFinish32WStorage {
            float weight[H];                          // 20,480 B (pre-scaled, bank-swizzled)
            uint4 input[4][Threads];                  //  8,192 B (4-stage ring x 128 threads)
            uint4 extra[ExtraSlots][Threads];         //  4,096 B
        };                                            // 32,768 B exact
        static_assert(sizeof(PrefillFinish32WStorage) == 32768, "PrefillFinish32WStorage must be 32 KB");
        __shared__ __align__(1024) PrefillFinish32WStorage fst;

        const int tid = int(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int h_lane = lane * 8;
        const int tokens = a.tokens;
        const float sink_eps = a.sink_eps;
        __ppu_bfloat16* __restrict__ y_base = a.y;
        uint8_t* __restrict__ y_fp8_base = a.y_fp8;

        for (int pos = tid * 4; pos < H; pos += Threads * 4) {
            primitives::cp_async_16(fst.weight + pos, a.weight_scaled + pos, true);
        }
        cute::cp_async_fence();
        cute::cp_async_wait<0>();
        __syncthreads();

        const int total_tasks = (tokens + TokensPerCta - 1) / TokensPerCta;
        auto prefetch4 = [&](int t_next) {
            const bool v_next = !TailRows || t_next < tokens;
            const int safe_next = v_next ? t_next : (tokens - 1);
            const auto* ys = y_base + int64_t(safe_next) * H + h_lane;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                primitives::cp_async_16(&fst.input[it][tid], ys + it * 256, v_next);
                cute::cp_async_fence();
            }
        };
        auto write_fp8_vec = [](uint8_t* dst, uint4 v, float inv) {
            const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&v);
            uint2 packed;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float2 lo = DG_BF1622FLOAT2(pairs[i * 2]);
                const float2 hi = DG_BF1622FLOAT2(pairs[i * 2 + 1]);
                reinterpret_cast<uint32_t*>(&packed)[i] = __hg_fp8x4_e4m3(
                    make_float4(lo.x * inv, lo.y * inv, hi.x * inv, hi.y * inv)).__x;
            }
            tix::st_global_wt_v2(dst, packed);
        };

        uint4 token_values[RegVectors];
        bool has_prev = false;
        uint8_t* prev_fp8_dst = nullptr;
        float prev_inv = 0.f;

        if (int(blockIdx.x) < total_tasks) prefetch4(int(blockIdx.x) * TokensPerCta + warp);

        for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x)) {
            const int t = task * TokensPerCta + warp;
            const bool valid = !TailRows || t < tokens;
            const int safe_t = valid ? t : (tokens - 1);
            const int mb64 = safe_t / 64;
            const int row64 = safe_t & 63;
            const float* p_tok = a.partials + (int64_t(mb64) * S * 64 + row64) * P;
            auto* y_row = y_base + int64_t(safe_t) * H + h_lane;

            float v = 0.f;
            float vals[S];
            #pragma unroll
            for (int sp = 0; sp < S; ++sp) {
                if (lane < 26) vals[sp] = p_tok[sp * 64 * P + lane];
            }
            #pragma unroll
            for (int sp = 0; sp < S; ++sp) {
                if (lane < 26) v += vals[sp];
            }

            const float sq = __shfl_sync(0xffffffff, v, 24);
            const float usq = __shfl_sync(0xffffffff, v, 25);
            const float coeff_inv = rsqrtf(sq / float(4 * H) + a.hc_eps);
            float norm_inv = rsqrtf(usq / float(H) + a.norm_eps);
            asm volatile("" : "+f"(norm_inv));

            float v_scaled = 0.f;
            if (lane < 24) {
                v_scaled = fmaf(v * coeff_inv, a.scales[lane < 4 ? 0 : lane < 8 ? 1 : 2], a.bases[lane]);
            }
            if (lane < 8 && valid) {
                const float sig = __ppu_sgmdf(v_scaled);
                if (lane < 4) a.new_pre[t * 4 + lane] = sig + a.pre_eps;
                else a.new_post[t * 4 + lane - 4] = sig * a.post_scale;
            }

            float c = __shfl_sync(0xffffffff, v_scaled, (lane & 15) + 8);
            float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2, 16));
            c = expf(c - mx);
            float sum = c + __shfl_xor_sync(0xffffffff, c, 1, 16);
            sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
            c = fmaf(c, __ppu_rcpf(sum), sink_eps);

            uint32_t token_amax = 0;
            auto consume = [&](int iter) {
                if (iter > 0) {
                    sum = c + __shfl_xor_sync(0xffffffff, c, 1, 16);
                    sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
                    c = c * __ppu_rcpf(sum + sink_eps);
                }
                if (has_prev) {
                    const uint4 old_v = (iter < RegVectors) ? token_values[iter] : fst.extra[iter - RegVectors][tid];
                    write_fp8_vec(prev_fp8_dst + iter * 256, old_v, prev_inv);
                }
                const int h = iter * 256 + h_lane;
                const uint4 input = fst.input[iter & 3][tid];
                const int swz = (h >> 3) & 4;
                const float4 w0 = *reinterpret_cast<const float4*>(fst.weight + (h ^ swz));
                const float4 w1 = *reinterpret_cast<const float4*>(fst.weight + ((h + 4) ^ swz));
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
                if constexpr (StoreBF16) {
                    if (valid) {
                        tix::st_global_wt_v4(y_row + iter * 256, output);
                    }
                }
                const auto* words = reinterpret_cast<const uint32_t*>(&output);
                const uint32_t m = __vmaxu2(__vmaxu2(words[0] & 0x7fff7fffu, words[1] & 0x7fff7fffu),
                                            __vmaxu2(words[2] & 0x7fff7fffu, words[3] & 0x7fff7fffu));
                token_amax = max(token_amax, max(m & 0xffffu, m >> 16));
                if (iter < RegVectors) token_values[iter] = output;
                else fst.extra[iter - RegVectors][tid] = output;

                sum = c + __shfl_xor_sync(0xffffffff, c, 4, 16);
                sum += __shfl_xor_sync(0xffffffff, sum, 8, 16);
                c = c * __ppu_rcpf(sum + sink_eps);
            };

            #pragma unroll
            for (int iter = 0; iter < Iters - 4; ++iter) {
                cute::cp_async_wait<3>();
                consume(iter);
                primitives::cp_async_16(&fst.input[iter & 3][tid], y_row + (iter + 4) * 256, valid);
                cute::cp_async_fence();
            }
            cute::cp_async_wait<3>(); consume(Iters - 4);
            cute::cp_async_wait<2>(); consume(Iters - 3);
            cute::cp_async_wait<1>(); consume(Iters - 2);
            cute::cp_async_wait<0>(); consume(Iters - 1);

            if (task + int(gridDim.x) < total_tasks) {
                prefetch4((task + int(gridDim.x)) * TokensPerCta + warp);
            }

            if (valid) {
                #pragma unroll
                for (int shift = 1; shift < 32; shift <<= 1) {
                    token_amax = max(token_amax, __shfl_xor_sync(0xffffffff, token_amax, shift));
                }
                float scale;
                compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(token_amax)), scale, prev_inv);
                if (lane == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t) * a.sf_stride_token] = scale;
                prev_fp8_dst = y_fp8_base + int64_t(t) * H + h_lane;
                has_prev = true;
                if (lane < 16) a.new_comb[t * 16 + lane] = c;
            } else {
                has_prev = false;
            }
        }
        if (has_prev) {
            #pragma unroll
            for (int iter = 0; iter < Iters; ++iter) {
                const uint4 old_v = (iter < RegVectors) ? token_values[iter] : fst.extra[iter - RegVectors][tid];
                write_fp8_vec(prev_fp8_dst + iter * 256, old_v, prev_inv);
            }
        }
        return;
    }

    if constexpr (StoreFP4 && !StoreFP8) {
        constexpr int Threads = 128;
        constexpr int TokensPerCta = 4;
        struct __align__(1024) PrefillFinishFP4Storage {
            float weight[H];                          // 20,480 B (pre-scaled, bank-swizzled)
            uint4 input[4][Threads];                  //  8,192 B (4-stage ring x 128 threads)
            uint32_t sf[TokensPerCta][H / 32];        //  2,560 B (MXFP4 biased_exp staging)
        };                                            // 31,232 B (31,744 aligned) <= 32,768 B
        static_assert(sizeof(PrefillFinishFP4Storage) <= 32768, "PrefillFinishFP4Storage exceeds 32 KB");
        __shared__ __align__(1024) PrefillFinishFP4Storage fst;

        const int tid = int(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int group_in_iter = lane >> 2;
        const int h_lane = lane * 8;
        const int tokens = a.tokens;
        const float sink_eps = a.sink_eps;
        __ppu_bfloat16* __restrict__ y_base = a.y;
        uint8_t* __restrict__ y_fp4_base = a.y_fp4;
        uint32_t* sf_ptr = &fst.sf[warp][group_in_iter];
        const uint32_t* sf_row = fst.sf[warp];

        for (int pos = tid * 4; pos < H; pos += Threads * 4) {
            primitives::cp_async_16(fst.weight + pos, a.weight_scaled + pos, true);
        }
        cute::cp_async_fence();
        cute::cp_async_wait<0>();
        __syncthreads();

        const int total_tasks = (tokens + TokensPerCta - 1) / TokensPerCta;
        auto prefetch4 = [&](int t_next) {
            const bool v_next = !TailRows || t_next < tokens;
            const int safe_next = v_next ? t_next : (tokens - 1);
            const auto* ys = y_base + int64_t(safe_next) * H + h_lane;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                primitives::cp_async_16(&fst.input[it][tid], ys + it * 256, v_next);
                cute::cp_async_fence();
            }
        };

        if (int(blockIdx.x) < total_tasks) prefetch4(int(blockIdx.x) * TokensPerCta + warp);

        for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x)) {
            const int t = task * TokensPerCta + warp;
            const bool valid = !TailRows || t < tokens;
            const int safe_t = valid ? t : (tokens - 1);
            const int mb64 = safe_t / 64;
            const int row64 = safe_t & 63;
            const float* p_tok = a.partials + (int64_t(mb64) * S * 64 + row64) * P;
            auto* y_row = y_base + int64_t(safe_t) * H + h_lane;
            auto* fp4_row = y_fp4_base + int64_t(safe_t) * (H / 2) + (h_lane >> 1);

            float v = 0.f;
            float vals[S];
            #pragma unroll
            for (int sp = 0; sp < S; ++sp) {
                if (lane < 26) vals[sp] = p_tok[sp * 64 * P + lane];
            }
            #pragma unroll
            for (int sp = 0; sp < S; ++sp) {
                if (lane < 26) v += vals[sp];
            }

            const float sq = __shfl_sync(0xffffffff, v, 24);
            const float usq = __shfl_sync(0xffffffff, v, 25);
            const float coeff_inv = rsqrtf(sq / float(4 * H) + a.hc_eps);
            float norm_inv = rsqrtf(usq / float(H) + a.norm_eps);
            asm volatile("" : "+f"(norm_inv));

            float v_scaled = 0.f;
            if (lane < 24) {
                v_scaled = fmaf(v * coeff_inv, a.scales[lane < 4 ? 0 : lane < 8 ? 1 : 2], a.bases[lane]);
            }
            if (lane < 8 && valid) {
                const float sig = __ppu_sgmdf(v_scaled);
                if (lane < 4) a.new_pre[t * 4 + lane] = sig + a.pre_eps;
                else a.new_post[t * 4 + lane - 4] = sig * a.post_scale;
            }

            float c = __shfl_sync(0xffffffff, v_scaled, (lane & 15) + 8);
            float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2, 16));
            c = expf(c - mx);
            float sum = c + __shfl_xor_sync(0xffffffff, c, 1, 16);
            sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
            c = fmaf(c, __ppu_rcpf(sum), sink_eps);

            auto consume = [&](int iter) {
                if (iter > 0) {
                    sum = c + __shfl_xor_sync(0xffffffff, c, 1, 16);
                    sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
                    c = c * __ppu_rcpf(sum + sink_eps);
                }
                const int h = iter * 256 + h_lane;
                const uint4 input = fst.input[iter & 3][tid];
                const int swz = (h >> 3) & 4;
                const float4 w0 = *reinterpret_cast<const float4*>(fst.weight + (h ^ swz));
                const float4 w1 = *reinterpret_cast<const float4*>(fst.weight + ((h + 4) ^ swz));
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
                if constexpr (StoreBF16) {
                    if (valid) {
                        tix::st_global_wt_v4(y_row + iter * 256, output);
                    }
                }
                const uint32_t biased_exp = mxfp4_biased_exp_from_amax(bf16x8_amax_bf16(output));
                if ((lane & 3) == 0) {
                    sf_ptr[iter * 8] = biased_exp;
                }
                const __ppu_bfloat162 scale_bf16x2 =
                    DG_BF162BF162(DG_USHORT_AS_BF16(static_cast<uint16_t>((254u - biased_exp) << 7)));
                const float2 f0 = DG_BF1622FLOAT2(__hmul2(ov[0], scale_bf16x2));
                const float2 f1 = DG_BF1622FLOAT2(__hmul2(ov[1], scale_bf16x2));
                const float2 f2 = DG_BF1622FLOAT2(__hmul2(ov[2], scale_bf16x2));
                const float2 f3 = DG_BF1622FLOAT2(__hmul2(ov[3], scale_bf16x2));
                const uint32_t b0 = tix::cvt_rte_fp4x2_f32(f0.y, f0.x);
                const uint32_t b1 = tix::cvt_rte_fp4x2_f32(f1.y, f1.x);
                const uint32_t b2 = tix::cvt_rte_fp4x2_f32(f2.y, f2.x);
                const uint32_t b3 = tix::cvt_rte_fp4x2_f32(f3.y, f3.x);
                const uint32_t fp4_word = __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
                if (valid) {
                    tix::st_global_wt_u32(fp4_row + iter * 128, fp4_word);
                }

                sum = c + __shfl_xor_sync(0xffffffff, c, 4, 16);
                sum += __shfl_xor_sync(0xffffffff, sum, 8, 16);
                c = c * __ppu_rcpf(sum + sink_eps);
            };

            #pragma unroll 4
            for (int iter = 0; iter < Iters - 4; ++iter) {
                cute::cp_async_wait<3>();
                consume(iter);
                primitives::cp_async_16(&fst.input[iter & 3][tid], y_row + (iter + 4) * 256, valid);
                cute::cp_async_fence();
            }
            cute::cp_async_wait<3>(); consume(Iters - 4);
            cute::cp_async_wait<2>(); consume(Iters - 3);
            cute::cp_async_wait<1>(); consume(Iters - 2);
            cute::cp_async_wait<0>(); consume(Iters - 1);

            if (task + int(gridDim.x) < total_tasks) {
                prefetch4((task + int(gridDim.x)) * TokensPerCta + warp);
            }

            if (valid) {
                __syncwarp();
                uint32_t* sf_dst = a.y_fp4_sf + int64_t(t) * (H / 128);
                auto pack_sf4 = [&](int idx) -> uint32_t {
                    const uint4 e = *reinterpret_cast<const uint4*>(sf_row + idx * 4);
                    return __byte_perm(__byte_perm(e.x, e.y, 0x0040), __byte_perm(e.z, e.w, 0x0040), 0x5410);
                };
                const uint32_t sf_w0 = pack_sf4(lane);
                tix::st_global_cs_u32(sf_dst + lane, sf_w0);
                if (lane < 8) {
                    const uint32_t sf_w1 = pack_sf4(32 + lane);
                    tix::st_global_cs_u32(sf_dst + 32 + lane, sf_w1);
                }
                if (lane < 16) a.new_comb[t * 16 + lane] = c;
            }
        }
        return;
    }

    constexpr int Threads = 64;
    constexpr int TokensPerCta = 4; // 2 warps x 2 half-warps (16 lanes/token)
    struct __align__(1024) PrefillFinishStorage {
        float weight[H];                          // 20,480 B (pre-scaled, bank-swizzled)
        uint4 input[4][2][Threads];               //  8,192 B (4-stage ring x 2 parts x 64 threads)
    };                                            // 28,672 B <= 32 KB
    static_assert(sizeof(PrefillFinishStorage) <= 32768, "PrefillFinishStorage exceeds 32 KB");
    __shared__ __align__(1024) PrefillFinishStorage fst;

    const int tid = int(threadIdx.x);
    const int hw = tid >> 4;                      // 0..3 (half-warp = token within CTA)
    const int hl = tid & 15;                      // 0..15 (16 lanes/token -> 128B/part, 256B/iter)
    const int h_lane = hl * 8;
    const int tokens = a.tokens;
    const float sink_eps = a.sink_eps;

    for (int pos = tid * 4; pos < H; pos += Threads * 4) {
        primitives::cp_async_16(fst.weight + pos, a.weight_scaled + pos, true);
    }
    cute::cp_async_fence();
    cute::cp_async_wait<0>();
    __syncthreads();

    const int total_tasks = (tokens + TokensPerCta - 1) / TokensPerCta;
    for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x)) {
        const int t = task * TokensPerCta + hw;
        const bool valid = !TailRows || t < tokens;
        const int safe_t = valid ? t : (tokens - 1);
        const int mb64 = safe_t / 64;
        const int row64 = safe_t & 63;
        const float* p_tok = a.partials + (int64_t(mb64) * S * 64 + row64) * P;
        auto* y_row = a.y + int64_t(safe_t) * H;

        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                primitives::cp_async_16(&fst.input[iter][part][tid],
                                        y_row + iter * 256 + h_lane + part * 128, valid);
            }
            cute::cp_async_fence();
        }

        // Half-warp reduction of 26 partials across S splits: each of 16 lanes handles col hl and col hl+16 (< 26).
        float v0 = 0.f, v1 = 0.f;
        float vals0[S], vals1[S];
        #pragma unroll
        for (int sp = 0; sp < S; ++sp) {
            vals0[sp] = p_tok[sp * 64 * P + hl];
            if (hl < 10) vals1[sp] = p_tok[sp * 64 * P + 16 + hl];
        }
        #pragma unroll
        for (int sp = 0; sp < S; ++sp) {
            v0 += vals0[sp];
            if (hl < 10) v1 += vals1[sp];
        }

        const float sq = __shfl_sync(0xffffffff, v1, 8, 16);
        const float usq = __shfl_sync(0xffffffff, v1, 9, 16);
        const float coeff_inv = rsqrtf(sq / float(4 * H) + a.hc_eps);
        float norm_inv = rsqrtf(usq / float(H) + a.norm_eps);
        asm volatile("" : "+f"(norm_inv));

        const float v0_scaled = fmaf(v0 * coeff_inv, a.scales[hl < 4 ? 0 : hl < 8 ? 1 : 2], a.bases[hl]);
        float v1_scaled = 0.f;
        if (hl < 8) v1_scaled = fmaf(v1 * coeff_inv, a.scales[2], a.bases[16 + hl]);

        if (hl < 8 && valid) {
            const float sig = __ppu_sgmdf(v0_scaled);
            if (hl < 4) a.new_pre[t * 4 + hl] = sig + a.pre_eps;
            else a.new_post[t * 4 + hl - 4] = sig * a.post_scale;
        }

        const float c_lo = __shfl_sync(0xffffffff, v0_scaled, (hl & 7) + 8, 16);
        const float c_hi = __shfl_sync(0xffffffff, v1_scaled, hl & 7, 16);
        float c = (hl < 8) ? c_lo : c_hi;
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1, 16));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2, 16));
        c = expf(c - mx);
        float sum = c + __shfl_xor_sync(0xffffffff, c, 1, 16);
        sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
        c = fmaf(c, __ppu_rcpf(sum), sink_eps);

        auto consume = [&](int iter) {
            if (iter > 0) {
                sum = c + __shfl_xor_sync(0xffffffff, c, 1, 16);
                sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
                c = c * __ppu_rcpf(sum + sink_eps);
            }
            const int h = iter * 256 + h_lane;
            auto normalize = [&](int part) {
                const uint4 input = fst.input[iter & 3][part][tid];
                const int hw_off = h + part * 128;
                const int swz = (hw_off >> 3) & 4;
                const float4 w0 = *reinterpret_cast<const float4*>(fst.weight + (hw_off ^ swz));
                const float4 w1 = *reinterpret_cast<const float4*>(fst.weight + ((hw_off + 4) ^ swz));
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
            };
            if constexpr (StoreFP8) {
                uint4 normalized[2];
                #pragma unroll
                for (int part = 0; part < 2; ++part) normalized[part] = normalize(part);
                store_norm<H, StoreBF16, true, SFBlockM, 2, false, true, StoreFP4>(
                    a, normalized, t, h, y_row + h, valid);
                sum = c + __shfl_xor_sync(0xffffffff, c, 4, 16);
                sum += __shfl_xor_sync(0xffffffff, sum, 8, 16);
                c = c * __ppu_rcpf(sum + sink_eps);
            } else {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const uint4 output = normalize(part);
                    if constexpr (StoreBF16) {
                        if (valid) {
                            tix::st_global_wt_v4(y_row + h + part * 128, output);
                        }
                    }
                    if (part == 0) {
                        sum = c + __shfl_xor_sync(0xffffffff, c, 4, 16);
                        sum += __shfl_xor_sync(0xffffffff, sum, 8, 16);
                        c = c * __ppu_rcpf(sum + sink_eps);
                    }
                }
            }
        };

        #pragma unroll 4
        for (int iter = 0; iter < Iters - 4; ++iter) {
            cute::cp_async_wait<3>();
            consume(iter);
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                primitives::cp_async_16(&fst.input[iter & 3][part][tid],
                                        y_row + (iter + 4) * 256 + h_lane + part * 128, valid);
            }
            cute::cp_async_fence();
        }
        cute::cp_async_wait<3>(); consume(Iters - 4);
        cute::cp_async_wait<2>(); consume(Iters - 3);
        cute::cp_async_wait<1>(); consume(Iters - 2);
        cute::cp_async_wait<0>(); consume(Iters - 1);

        if (valid) a.new_comb[t * 16 + hl] = c;
    }
#endif
}


// Low-latency decode kernel for shifted Mega-mHC (H=5120, Iters=20):
// - KWarps=5, S=32, TileM=16/32/48/64: in-CTA K-reduction, wbinv-free CG barrier,
//   shared async weight[H], and fused Norm || Mix (SplitNormMix for TileM=16).
// - KWarps=1, TileM=80/96: single-group 1x fn weight load with fused 1-token/CTA Norm || Mix.
template<bool Stream, typename T>
__device__ __forceinline__ void st_dec_out_v4(T* ptr, const uint4& val) {
    if constexpr (Stream) tix::st_global_cs_v4(ptr, val);
    else tix::st_global_wt_v4(ptr, val);
}
template<bool Stream, typename T>
__device__ __forceinline__ void st_dec_out_v2(T* ptr, const uint2& val) {
    if constexpr (Stream) tix::st_global_cs_v2(ptr, val);
    else tix::st_global_wt_v2(ptr, val);
}
template<bool Stream, typename T>
__device__ __forceinline__ void st_dec_out_u32(T* ptr, uint32_t val) {
    if constexpr (Stream) tix::st_global_cs_u32(ptr, val);
    else tix::st_global_wt_u32(ptr, val);
}

template<int H, int S, int TileM, int KWarps, bool TailRows=false,
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=true, bool StoreFP4=false>
__device__ __forceinline__ void ppu0015_mega_mhc_decode_device(Args a) {
    static_assert(H == 5120 && ((S == 32 && KWarps == 5 &&
                                 (TileM == 16 || TileM == 32 || TileM == 48 || TileM == 64)) ||
                                (KWarps == 1 && S >= 80 && S <= 160 &&
                                 (TileM == 80 || TileM == 96))),
                  "ppu0015_mega_mhc_decode_device expects (S=32,KW=5,TM=16/32/48/64) or (KW=1,TM=80/96)");
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    if constexpr (KWarps == 1) {
        // Single-group KWarps=1 compact-K path (TileM=80/96): 1 warp per 16 rows, 1x fn load, fused epilogue.
        constexpr int Iters = 20;
        constexpr int Warps = TileM / 16;
        constexpr int Threads = Warps * 32;
        constexpr int K = 32;
        constexpr int TotalK = H / K; // 160
        constexpr int BCubeStride = 24 * 32;
        constexpr int ASwizzle = 1;
        constexpr int PStride = 25;
        constexpr int ResidualRows = 16;

        constexpr bool Kw1Dbuf = (TotalK > S);
        struct __align__(1024) Kw1Storage {
            float weights[Kw1Dbuf ? 2 : 1][4][BCubeStride];    // 12 or 24 KB
            __ppu_bfloat16 inputs[Warps][4][ResidualRows * K]; // Warps * 4,096 B
        };
        __shared__ __align__(1024) Kw1Storage storage;

        const int tid = int(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int tokens = a.tokens;
        const int mb = int(blockIdx.x);
        const int split = int(blockIdx.y);
        const int64_t tokens_pad = int64_t((tokens + TileM - 1) / TileM) * TileM;
        auto* padding = reinterpret_cast<__ppu_bfloat16*>(a.partials + tokens_pad * S * (PStride + 1));
        const int k_off = (lane & 3) * 8;
        auto& inputs = storage.inputs[warp];

        constexpr int q = TotalK / S;
        constexpr int r_rem = TotalK % S;
        int begin_k, end_k;
        if constexpr (r_rem == 0) {
            begin_k = split * q;
            end_k = begin_k + q;
        } else {
            if (split < r_rem) { begin_k = split * (q + 1); end_k = begin_k + q + 1; }
            else { begin_k = r_rem * (q + 1) + (split - r_rem) * q; end_k = begin_k + q; }
        }
        const int kt = end_k - begin_k;

        auto load_b_quad = [&](float* dest, int k_col) { primitives::tc02::aiu_load_fn_quad_f32<H>(dest, a.fn, k_col); };
        auto load_res_quad = [&](int k_col) { primitives::tc02::aiu_load_res_quad_bf16<H, ResidualRows, K, ASwizzle>(inputs[0], a.residual, tokens, k_col, mb * TileM + warp * ResidualRows); };

        if (lane == 0) load_res_quad(begin_k * K);
        cute::cp_async_fence();
        if (tid == 32) load_b_quad(storage.weights[0][0], begin_k * K);
        if (warp == 1) cute::cp_async_fence();

        float4 res_pre[2], res_post[2], res_comb[2][4];
        __ppu_bfloat16* res_row_base[2];
        __ppu_bfloat16* y_row_base[2];
        const __ppu_bfloat16* x_row_base[2];
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int row = warp * 16 + part * 8 + (lane >> 2);
            const int t = mb * TileM + row;
            if (!TailRows || t < tokens) {
                res_pre[part] = *reinterpret_cast<const float4*>(a.pre + t * 4);
                res_post[part] = *reinterpret_cast<const float4*>(a.post + t * 4);
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    res_comb[part][j] = *reinterpret_cast<const float4*>(a.comb + t * 16 + j * 4);
                res_row_base[part] = a.new_residual + int64_t(t) * (4 * H);
                y_row_base[part] = a.y + int64_t(t) * H;
                x_row_base[part] = a.x + int64_t(t) * H;
            } else {
                res_pre[part] = make_float4(0, 0, 0, 0);
                res_post[part] = make_float4(0, 0, 0, 0);
                #pragma unroll
                for (int j = 0; j < 4; ++j) res_comb[part][j] = make_float4(0, 0, 0, 0);
                res_row_base[part] = padding + int64_t(t - tokens) * (5 * H);
                y_row_base[part] = padding + int64_t(t - tokens) * (5 * H) + 4 * H;
                x_row_base[part] = padding + int64_t(t - tokens) * (5 * H) + 4 * H;
            }
        }

        float acc[12] = {}, sq[2] = {}, usq[2] = {};
        uint4 x_preload[2];
        auto load_x = [&](int k_col) {
            #pragma unroll
            for (int xp = 0; xp < 2; ++xp) {
                const int row = warp * 16 + xp * 8 + (lane >> 2);
                const int t = mb * TileM + row;
                x_preload[xp] = (!TailRows || t < tokens)
                    ? *reinterpret_cast<const uint4*>(x_row_base[xp] + k_col + k_off)
                    : make_uint4(0, 0, 0, 0);
            }
        };
        load_x(begin_k * K);

        #pragma unroll 1
        for (int ki = 0; ki < kt; ++ki) {
            const int k_base = (begin_k + ki) * K;
            if (warp == 1) cute::cp_async_wait<1>();
            else cute::cp_async_wait<0>();
            __syncwarp();

            uint4 delayed_u;
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int row = warp * 16 + part * 8 + (lane >> 2);
                const int off = (row % ResidualRows) * K + (k_off ^ (((row >> 1) & 3) * 8));
                const uint4 x_cur = x_preload[part];
                const float* pre_f = reinterpret_cast<const float*>(&res_pre[part]);
                const float* post_f = reinterpret_cast<const float*>(&res_post[part]);
                const float* comb_f = reinterpret_cast<const float*>(res_comb[part]);

                uint4 old_v[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    old_v[j] = *reinterpret_cast<const uint4*>(inputs[j] + off);

                uint4 packed_r[4];
                #pragma unroll
                for (int z = 0; z < 8; z += 2) {
                    float old[5][2];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&old_v[j])[z >> 1]);
                        old[j][0] = f2.x; old[j][1] = f2.y;
                    }
                    {
                        const float2 f2 = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&x_cur)[z >> 1]);
                        old[4][0] = f2.x; old[4][1] = f2.y;
                    }
                    #pragma unroll
                    for (int route = 0; route < 4; ++route) {
                        const float post = post_f[route];
                        float v0 = old[4][0] * post, v1 = old[4][1] * post;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float c = comb_f[j * 4 + route];
                            v0 = fmaf(old[j][0], c, v0);
                            v1 = fmaf(old[j][1], c, v1);
                        }
                        reinterpret_cast<__ppu_bfloat162*>(&packed_r[route])[z >> 1] = DG_FLOATS2BF162_RN(v0, v1);
                    }
                }

                __ppu_bfloat16* res_out = res_row_base[part] + k_base + k_off;
                float u[8] = {};
                #pragma unroll
                for (int route = 0; route < 4; ++route) {
                    const float pre = pre_f[route];
                    #pragma unroll
                    for (int z = 0; z < 8; z += 2) {
                        const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&packed_r[route])[z >> 1]);
                        sq[part] = fmaf(v.x, v.x, sq[part]);
                        sq[part] = fmaf(v.y, v.y, sq[part]);
                        u[z] = fmaf(v.x, pre, u[z]);
                        u[z + 1] = fmaf(v.y, pre, u[z + 1]);
                    }
                    const uint4 v = packed_r[route];
                    const uint4 matrix_packed = make_uint4(
                        __byte_perm(v.x, v.z, 0x5410), __byte_perm(v.x, v.z, 0x7632),
                        __byte_perm(v.y, v.w, 0x5410), __byte_perm(v.y, v.w, 0x7632));
                    cutlass::arch::shared_store<16>(
                        static_cast<uint32_t>(__cvta_generic_to_shared(inputs[route] + off)),
                        &matrix_packed);
                    tix::st_global_wt_v4(res_out + route * H, v);
                }

                uint4 packed_u;
                #pragma unroll
                for (int z = 0; z < 8; z += 2)
                    reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z >> 1] = DG_FLOATS2BF162_RN(u[z], u[z + 1]);
                if (part == 1) {
                    delayed_u = packed_u;
                } else {
                    #pragma unroll
                    for (int z = 0; z < 8; z += 2) {
                        const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&packed_u)[z >> 1]);
                        usq[0] = fmaf(v.x, v.x, usq[0]);
                        usq[0] = fmaf(v.y, v.y, usq[0]);
                    }
                    *reinterpret_cast<uint4*>(y_row_base[0] + k_base + k_off) = packed_u;
                }
            }

            if (warp == 1) cute::cp_async_wait<0>();
            __syncthreads();

            uint32_t next_route_a[8];
            const int wbuf = Kw1Dbuf ? (ki & 1) : 0;
            #pragma unroll
            for (int route = 0; route < 4; ++route) {
                uint32_t b_packet[2][12];
                #pragma unroll
                for (int packet = 0; packet < 2; ++packet)
                    manual_lifetime_load_n24<BCubeStride>(b_packet[packet], storage.weights[wbuf][route], packet * 2);

                if (route == 0 && ki + 1 < kt) load_x((begin_k + ki + 1) * K);

                if constexpr (!Kw1Dbuf) {
                    if (route == 3 && ki + 1 < kt) {
                        __syncthreads();
                        if (tid == 32) load_b_quad(storage.weights[0][0], (begin_k + ki + 1) * K);
                        if (warp == 1) cute::cp_async_fence();
                    }
                }

                float r[16];
                if (route < 3) {
                    #pragma unroll
                    for (int packet = 0; packet < 2; ++packet) {
                        uint32_t packed[4];
                        cute::PPU0015_TSM_LD_SWZL<float, 64, K / 2, false, false, 1>::copy(
                            packed, inputs[route], packet * 8, 0);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int i = packet * 8 + (j >> 1) * 4 + (j & 1);
                            r[i] = __uint_as_float(packed[j] << 16);
                            r[i + 2] = __uint_as_float(packed[j] & 0xffff0000u);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int packet = 0; packet < 2; ++packet) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int i = packet * 8 + (j >> 1) * 4 + (j & 1);
                            r[i] = __uint_as_float(next_route_a[packet * 4 + j] << 16);
                            r[i + 2] = __uint_as_float(next_route_a[packet * 4 + j] & 0xffff0000u);
                        }
                    }
                }

                if (route == 2) {
                    #pragma unroll
                    for (int packet = 0; packet < 2; ++packet)
                        cute::PPU0015_TSM_LD_SWZL<float, 64, K / 2, false, false, 1>::copy(
                            next_route_a + packet * 4, inputs[3], packet * 8, 0);
                    if (ki + 1 < kt) {
                        __syncwarp();
                        if (lane == 0) load_res_quad((begin_k + ki + 1) * K);
                        cute::cp_async_fence();
                        if constexpr (Kw1Dbuf) {
                            if (tid == 32) load_b_quad(storage.weights[(ki + 1) & 1][0], (begin_k + ki + 1) * K);
                            if (warp == 1) cute::cp_async_fence();
                        }
                    }
                }

                #pragma unroll
                for (int packet = 0; packet < 2; ++packet)
                    manual_lifetime_drain_n24(acc, reinterpret_cast<const uint32_t*>(r + packet * 8), b_packet[packet]);

                if (route == 2) {
                    #pragma unroll
                    for (int z = 0; z < 8; z += 2) {
                        const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&delayed_u)[z >> 1]);
                        usq[1] = fmaf(v.x, v.x, usq[1]);
                        usq[1] = fmaf(v.y, v.y, usq[1]);
                    }
                    *reinterpret_cast<uint4*>(y_row_base[1] + k_base + k_off) = delayed_u;
                }
            }
        }

        // Write coalesced [mb][split][TileM][25] partials and contiguous [t][S] usq partials
        float* p = a.partials + (int64_t(mb) * S + split) * TileM * PStride;
        float* p_usq = a.partials + tokens_pad * S * PStride;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int row = warp * 16 + (i & 1) * 8 + (lane >> 2);
            const int c = (i >> 1) * 8 + (lane & 3) * 2;
            p[row * PStride + c] = acc[i * 2];
            p[row * PStride + c + 1] = acc[i * 2 + 1];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float ss = sq[i], uu = usq[i];
            #pragma unroll
            for (int d = 2; d >= 1; d >>= 1) {
                ss += __shfl_xor_sync(0xffffffff, ss, d);
                uu += __shfl_xor_sync(0xffffffff, uu, d);
            }
            if ((lane & 3) == 0) {
                const int row = warp * 16 + i * 8 + (lane >> 2);
                const int t = mb * TileM + row;
                p[row * PStride + 24] = ss;
                if (!TailRows || t < tokens) p_usq[int64_t(t) * S + split] = uu;
            }
        }

        const uint64_t phase_target = phase_barrier_arrive_u64<S>(a.counters, tid, mb);

        // Fused 1-token/CTA epilogue: TileM=80 (4 Norm + 1 Mix), TileM=96 (5 Norm + 1 Mix).
        if constexpr (S >= TileM) {
            const int t = mb * TileM + split;
            if (split >= TileM) return;
            if constexpr (TailRows) { if (t >= tokens) return; }

            constexpr int NormWarps = (Warps >= 6) ? 5 : 4; // 4 for TM80 (5 packs), 5 for TM96 (4 packs)
            constexpr int NormThreads = NormWarps * 32;
            constexpr int PackStride = NormThreads * 8;
            constexpr int Packs = H / PackStride;
            struct __align__(1024) Fused1TokStorage {
                __ppu_bfloat16 weight[H];
                uint4 buf[Packs][NormThreads];
                float warp_sum[NormWarps];
                uint32_t warp_amax[NormWarps];
                uint32_t fp4_sf[H / 128];
            };
            static_assert(sizeof(Fused1TokStorage) <= sizeof(Kw1Storage), "Fused1TokStorage overflow");
            auto& fst = *reinterpret_cast<Fused1TokStorage*>(&storage);

            const bool is_norm = (warp < NormWarps);
            if (tid == 0) primitives::tc02::aiu_copy_row_bf16<H>(fst.weight, a.weight);
            if (is_norm) cute::cp_async_fence();

            phase_barrier_wait_u64(a.counters, tid, mb, phase_target);

            if (is_norm) {
                auto* y_row = a.y + int64_t(t) * H;
                #pragma unroll
                for (int pack = 0; pack < 2; ++pack)
                    primitives::cp_async_16(&fst.buf[pack][tid], y_row + pack * PackStride + tid * 8, true);
                cute::cp_async_fence();
                #pragma unroll
                for (int pack = 2; pack < Packs; ++pack)
                    primitives::cp_async_16(&fst.buf[pack][tid], y_row + pack * PackStride + tid * 8, true);
                cute::cp_async_fence();

                const float* usq_ptr = a.partials + tokens_pad * S * PStride + int64_t(t) * S;
                float usq_local = 0.f;
                if constexpr (S % 4 == 0 && S <= 128) {
                    if (tid < S / 4) {
                        const float4 v4 = *reinterpret_cast<const float4*>(usq_ptr + tid * 4);
                        usq_local = (v4.x + v4.y) + (v4.z + v4.w);
                    }
                    #pragma unroll
                    for (int shift = 16; shift >= 1; shift >>= 1)
                        usq_local += __shfl_xor_sync(0xffffffff, usq_local, shift);
                    if (tid == 0) fst.warp_sum[0] = usq_local;
                } else {
                    #pragma unroll
                    for (int s = tid; s < S; s += NormThreads) usq_local += usq_ptr[s];
                    #pragma unroll
                    for (int shift = 16; shift >= 1; shift >>= 1)
                        usq_local += __shfl_xor_sync(0xffffffff, usq_local, shift);
                    if (lane == 0) fst.warp_sum[warp] = usq_local;
                }
                cute::cp_async_wait<1>();
                asm volatile("ppu.bar.sync 1, %0;" :: "r"(NormThreads) : "memory");

                float usq_tot = fst.warp_sum[0];
                if constexpr (!(S % 4 == 0 && S <= 128)) {
                    #pragma unroll
                    for (int w = 1; w < NormWarps; ++w) usq_tot += fst.warp_sum[w];
                }
                float inverse = rsqrtf(fmaf(usq_tot, 1.f / float(H), a.norm_eps));
                asm volatile("" : "+f"(inverse));
                const float norm_scale = a.norm_scale;
                uint32_t token_amax = 0;
                uint32_t sf_reg = 0;
                const int lane_pair = lane >> 1;
                const int sf_src_lane = (lane & 1) << 4;
                uint4 norm_out[Packs];
                #pragma unroll
                for (int pack = 0; pack < Packs; ++pack) {
                    if (pack == 2) cute::cp_async_wait<0>();
                    const int h = pack * PackStride + tid * 8;
                    const uint4 u_vec = fst.buf[pack][tid];
                    const uint4 w_vec = *reinterpret_cast<const uint4*>(fst.weight + h);
                    const auto* uv = reinterpret_cast<const __ppu_bfloat162*>(&u_vec);
                    const auto* wv = reinterpret_cast<const __ppu_bfloat162*>(&w_vec);
                    uint4 output;
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const float2 u = DG_BF1622FLOAT2(uv[z]);
                        const float2 w = DG_BF1622FLOAT2(wv[z]);
                        reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                            DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                                  __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
                    }
                    const uint32_t local_amax = bf16x8_amax_u16(output);
                    if constexpr (StoreFP4) {
                        uint32_t fp4_word, sf_word;
                        quantize_mxfp4_word(output, local_amax, fp4_word, sf_word);
                        if constexpr (StoreBF16) tix::st_global_wt_v4(y_row + h, output);
                        tix::st_global_wt_u32(a.y_fp4 + int64_t(t) * (H / 2) + (h >> 1), fp4_word);
                        const uint32_t sf_src = __shfl_sync(0xffffffff, sf_word, sf_src_lane);
                        sf_reg = (lane_pair == pack) ? sf_src : sf_reg;
                    } else {
                        if constexpr (StoreBF16) tix::st_global_wt_v4(y_row + h, output);
                    }
                    token_amax = max(token_amax, local_amax);
                    norm_out[pack] = output;
                }
                if constexpr (StoreFP4) {
                    if (lane < 2 * Packs) fst.fp4_sf[(lane >> 1) * (NormWarps * 2) + warp * 2 + (lane & 1)] = sf_reg;
                }
                #pragma unroll
                for (int shift = 1; shift < 32; shift <<= 1)
                    token_amax = max(token_amax, __shfl_xor_sync(0xffffffff, token_amax, shift));
                if (lane == 0) fst.warp_amax[warp] = token_amax;
                asm volatile("ppu.bar.sync 2, %0;" :: "r"(NormThreads) : "memory");
                if constexpr (StoreFP4) {
                    if (tid < 40) tix::st_global_cs_u32(a.y_fp4_sf + int64_t(t) * (H / 128) + tid, fst.fp4_sf[tid]);
                }
                uint32_t amax = max(max(fst.warp_amax[0], fst.warp_amax[1]), max(fst.warp_amax[2], fst.warp_amax[3]));
                if constexpr (NormWarps == 5) amax = max(amax, fst.warp_amax[4]);
                float scale, fp8_inv;
                compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(amax)), scale, fp8_inv);
                if (tid == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t) * a.sf_stride_token] = scale;
                uint8_t* dst = a.y_fp8 + int64_t(t) * H + tid * 8;
                #pragma unroll
                for (int pack = 0; pack < Packs; ++pack) {
                    const uint4 in = norm_out[pack];
                    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&in);
                    uint2 packed;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float2 lo = DG_BF1622FLOAT2(pairs[i * 2]);
                        const float2 hi = DG_BF1622FLOAT2(pairs[i * 2 + 1]);
                        reinterpret_cast<uint32_t*>(&packed)[i] = __hg_fp8x4_e4m3(
                            make_float4(lo.x * fp8_inv, lo.y * fp8_inv, hi.x * fp8_inv, hi.y * fp8_inv)).__x;
                    }
                    tix::st_global_wt_v2(dst + pack * PackStride, packed);
                }
            } else {
                const float* pt = a.partials + (int64_t(mb) * S * TileM + split) * PStride;
                float mix_v = 0.f;
                constexpr int Chunk = 16;
                float cur[Chunk];
                #pragma unroll
                for (int j = 0; j < Chunk; ++j)
                    if (lane < 25 && j < S) cur[j] = pt[j * TileM * PStride + lane];
                #pragma unroll
                for (int base = 0; base < S; base += Chunk) {
                    float nxt[Chunk];
                    if (base + Chunk < S) {
                        #pragma unroll
                        for (int j = 0; j < Chunk; ++j)
                            if (lane < 25 && base + Chunk + j < S) nxt[j] = pt[(base + Chunk + j) * TileM * PStride + lane];
                    }
                    #pragma unroll
                    for (int j = 0; j < Chunk; ++j)
                        if (lane < 25 && base + j < S) mix_v += cur[j];
                    if (base + Chunk < S) {
                        #pragma unroll
                        for (int j = 0; j < Chunk; ++j) cur[j] = nxt[j];
                    }
                }
                const float sq_tot = __shfl_sync(0xffffffff, mix_v, 24);
                const float scale = rsqrtf(fmaf(sq_tot, 1.f / float(4 * H), a.hc_eps));
                float c = fmaf(__shfl_sync(0xffffffff, mix_v, lane < 16 ? lane + 8 : 0) * scale,
                               a.scales[2], a.bases[lane < 16 ? lane + 8 : 0]);
                if (lane < 8) {
                    const float val = fmaf(mix_v * scale, a.scales[lane >= 4], a.bases[lane]);
                    const float sig = __ppu_sgmdf(val);
                    if (lane < 4) a.new_pre[int64_t(t) * 4 + lane] = sig + a.pre_eps;
                    else a.new_post[int64_t(t) * 4 + lane - 4] = sig * a.post_scale;
                }
                float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
                c = expf(c - mx);
                float sum = c + __shfl_xor_sync(0xffffffff, c, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                c = fmaf(c, __ppu_rcpf(sum), a.sink_eps);
                sum = c + __shfl_xor_sync(0xffffffff, c, 4);
                sum += __shfl_xor_sync(0xffffffff, sum, 8);
                c = c * __ppu_rcpf(sum + a.sink_eps);
                #pragma unroll
                for (int iter = 1; iter < Iters; ++iter) {
                    sum = c + __shfl_xor_sync(0xffffffff, c, 1);
                    sum += __shfl_xor_sync(0xffffffff, sum, 2);
                    c = c * __ppu_rcpf(sum + a.sink_eps);
                    sum = c + __shfl_xor_sync(0xffffffff, c, 4);
                    sum += __shfl_xor_sync(0xffffffff, sum, 8);
                    c = c * __ppu_rcpf(sum + a.sink_eps);
                }
                if (lane < 16) a.new_comb[t * 16 + lane] = c;
            }
            return;
        }
        return;
    } else {
    constexpr int Iters = 20;
    constexpr int MWarps = TileM / 16;
    constexpr int Warps = MWarps * KWarps;
    constexpr int Threads = Warps * 32;
    constexpr int KSub = 32;
    constexpr int K = KSub * KWarps;            // 160 (= H / S, one tile per split)
    constexpr int BCubeStride = 24 * 32;
    constexpr int ASwizzle = 1;
    constexpr int DecPStride = 32;
    constexpr int DecRowStride = S * DecPStride;

    constexpr bool LoadAllRoutes = (StoreFP8 && PerTokenFP8) || (TileM == 16);
    constexpr int WeightStages = LoadAllRoutes ? 4 : 2;
    constexpr int InputRows = (TileM == 32 || TileM == 64) ? 32 : 16;
    constexpr int ReadWarps = InputRows / 16;
    struct __align__(1024) DecodeStorage {
        float weights[KWarps][WeightStages][BCubeStride];
        __ppu_bfloat16 inputs[KWarps][TileM / InputRows][4][InputRows * KSub];
    };
    constexpr int KwRedCols = 40;  // padded row stride: conflict-free K-warp reduction stores/loads
    __shared__ __align__(1024) DecodeStorage storage;
    // Dedicated K-warp reduction buffer (51,200 B; total static SMEM 194,560 <= 262,144 B) so
    // each warp can write its partials as soon as its route loop finishes, without waiting
    // for the other warps to finish reading storage.
    __shared__ __align__(1024) float kw_red[KWarps][TileM][KwRedCols];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mw = warp % MWarps;
    const int kw = warp / MWarps;
    const int tokens = a.tokens;
    const int mb = int(blockIdx.x);
    const int split = int(blockIdx.y);
    const int64_t tokens_pad = int64_t((tokens + TileM - 1) / TileM) * TileM;
    auto* padding = reinterpret_cast<__ppu_bfloat16*>(a.partials + tokens_pad * S * (DecPStride + 1));

    auto load_b = [&](float* dest, int k_col) {
        constexpr int Routes = LoadAllRoutes ? 4 : 1;
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b32"
            "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
            :: "r"((void*)dest), "l"(a.fn),
            "r"(LoadAllRoutes ? H : 4 * H), "r"(24), "r"(Routes), "r"(32), "r"(24), "r"(Routes),
            "l"(uint64_t(4 * H * sizeof(float))),
            "l"(uint64_t((LoadAllRoutes ? H : KSub) * sizeof(float))),
            "r"(k_col), "r"(0), "r"(0), "r"(0));
    };

    const int k_base = split * K + kw * KSub;
    // Split fences so Mix starts as soon as inputs arrive while cold a.fn weights stay in flight.
    const int row_group = TileM == InputRows ? 0 : mw / ReadWarps;
    auto& inputs = storage.inputs[kw][row_group];
    if ((TileM == InputRows ? mw == 0 : mw % ReadWarps == 0) && lane == 0) {
        primitives::tc02::aiu_load_res_quad_bf16<H, InputRows, KSub, ASwizzle>(
            inputs[0], a.residual, tokens, k_base, mb * TileM + row_group * InputRows);
    }
    cute::cp_async_fence();
    if (mw == 0 && lane == 0) load_b(storage.weights[kw][0], k_base);
    if (!LoadAllRoutes && (MWarps == 1 ? mw == 0 : mw == 1) && lane == 0) load_b(storage.weights[kw][1], H + k_base);
    cute::cp_async_fence();

    float4 res_pre[2], res_post[2], res_comb[2][4];
    __ppu_bfloat16* res_row_base[2];
    __ppu_bfloat16* y_row_base[2];
    const __ppu_bfloat16* x_row_base[2];
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int row = mw * 16 + part * 8 + (lane >> 2);
        const int t = mb * TileM + row;
        if (!TailRows || t < tokens) {
            res_pre[part] = *reinterpret_cast<const float4*>(a.pre + t * 4);
            res_post[part] = *reinterpret_cast<const float4*>(a.post + t * 4);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                res_comb[part][j] = *reinterpret_cast<const float4*>(a.comb + t * 16 + j * 4);
            res_row_base[part] = a.new_residual + int64_t(t) * (4 * H);
            y_row_base[part] = a.y + int64_t(t) * H;
            x_row_base[part] = a.x + int64_t(t) * H;
        } else {
            res_pre[part] = make_float4(0, 0, 0, 0);
            res_post[part] = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) res_comb[part][j] = make_float4(0, 0, 0, 0);
            res_row_base[part] = padding + int64_t(t - tokens) * (5 * H);
            y_row_base[part] = padding + int64_t(t - tokens) * (5 * H) + 4 * H;
            x_row_base[part] = padding + int64_t(t - tokens) * (5 * H) + 4 * H;
        }
    }

    auto kw_sync = [&]() __attribute__((always_inline)) {
        if constexpr (TileM == 32) asm volatile("ppu.bar.sync %0, 64;" :: "r"(kw + 1) : "memory");
        else if constexpr (TileM == 48) asm volatile("ppu.bar.sync %0, 96;" :: "r"(kw + 1) : "memory");
        else if constexpr (TileM == 64) asm volatile("ppu.bar.sync %0, 128;" :: "r"(kw + 1) : "memory");
        else __syncwarp();
    };

    // Issue coalesced direct loads of a.x before waiting on residual AIU.
    const int k_off = (lane & 3) * 8;
    uint4 x_preload[2];
    #pragma unroll
    for (int xp = 0; xp < 2; ++xp) {
        const int row = mw * 16 + xp * 8 + (lane >> 2);
        const int t = mb * TileM + row;
        x_preload[xp] = (!TailRows || t < tokens)
            ? *reinterpret_cast<const uint4*>(x_row_base[xp] + k_base + k_off)
            : make_uint4(0, 0, 0, 0);
    }
    if constexpr (TileM == 64) {
        if (mw == 0) cute::cp_async_wait<1>();
        else if (mw % ReadWarps == 0) cute::cp_async_wait<0>();
        asm volatile("ppu.bar.sync %0, 64;" :: "r"(6 + 2 * kw + row_group) : "memory");
    } else if constexpr (InputRows == 16) {
        if (mw == 0) cute::cp_async_wait<1>();
        else cute::cp_async_wait<0>();
        __syncwarp();
    } else {
        if (mw == 0) cute::cp_async_wait<1>();
        kw_sync();
    }

    float acc[12] = {};
    float sq[2] = {}, usq[2] = {};
    uint4 delayed_u;
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int row = mw * 16 + part * 8 + (lane >> 2);
        const int off = (TileM == InputRows ? row : row % InputRows) * KSub + (k_off ^ (((row >> 1) & 3) * 8));
        const uint4 x_cur = x_preload[part];
        const float* pre_f = reinterpret_cast<const float*>(&res_pre[part]);
        const float* post_f = reinterpret_cast<const float*>(&res_post[part]);
        const float* comb_f = reinterpret_cast<const float*>(res_comb[part]);

        uint4 old_v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            old_v[j] = *reinterpret_cast<const uint4*>(inputs[j] + off);

        uint4 packed_r[4];
        #pragma unroll
        for (int z = 0; z < 8; z += 2) {
            float old[5][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&old_v[j])[z >> 1]);
                old[j][0] = f2.x; old[j][1] = f2.y;
            }
            {
                const float2 f2 = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&x_cur)[z >> 1]);
                old[4][0] = f2.x; old[4][1] = f2.y;
            }
            #pragma unroll
            for (int route = 0; route < 4; ++route) {
                const float post = post_f[route];
                float v0 = old[4][0] * post, v1 = old[4][1] * post;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float c = comb_f[j * 4 + route];
                    v0 = fmaf(old[j][0], c, v0);
                    v1 = fmaf(old[j][1], c, v1);
                }
                reinterpret_cast<__ppu_bfloat162*>(&packed_r[route])[z >> 1] = DG_FLOATS2BF162_RN(v0, v1);
            }
        }

        __ppu_bfloat16* res_out = res_row_base[part] + k_base + k_off;
        float u[8] = {};
        #pragma unroll
        for (int route = 0; route < 4; ++route) {
            const float pre = pre_f[route];
            #pragma unroll
            for (int z = 0; z < 8; z += 2) {
                const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&packed_r[route])[z >> 1]);
                sq[part] = fmaf(v.x, v.x, sq[part]);
                sq[part] = fmaf(v.y, v.y, sq[part]);
                u[z] = fmaf(v.x, pre, u[z]);
                u[z + 1] = fmaf(v.y, pre, u[z + 1]);
            }
            const uint4 v = packed_r[route];
            const uint4 matrix_packed = make_uint4(
                __byte_perm(v.x, v.z, 0x5410), __byte_perm(v.x, v.z, 0x7632),
                __byte_perm(v.y, v.w, 0x5410), __byte_perm(v.y, v.w, 0x7632));
            cutlass::arch::shared_store<16>(
                static_cast<uint32_t>(__cvta_generic_to_shared(inputs[route] + off)),
                &matrix_packed);
            st_dec_out_v4<!(TileM == 16 && TailRows)>(res_out + route * H, v);
        }

        uint4 packed_u;
        #pragma unroll
        for (int z = 0; z < 8; z += 2)
            reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z >> 1] = DG_FLOATS2BF162_RN(u[z], u[z + 1]);
        if (part == 1) {
            delayed_u = packed_u;
        } else {
            #pragma unroll
            for (int z = 0; z < 8; z += 2) {
                const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&packed_u)[z >> 1]);
                usq[0] = fmaf(v.x, v.x, usq[0]);
                usq[0] = fmaf(v.y, v.y, usq[0]);
            }
            tix::st_global_cg_v4(y_row_base[0] + k_base + k_off, packed_u);
        }
    }
    cute::cp_async_wait<0>();
    kw_sync();

    uint32_t next_route_a[8];
    const int row_in_half = (TileM == InputRows ? mw : mw % ReadWarps) * 16;
    #pragma unroll
    for (int route = 0; route < 4; ++route) {
        if (!LoadAllRoutes && route == 3) {
            if (mw == 0) cute::cp_async_wait<0>();
            kw_sync();
        }
        uint32_t b_packet[2][12];
        #pragma unroll
        for (int packet = 0; packet < 2; ++packet)
            manual_lifetime_load_n24<BCubeStride>(b_packet[packet], storage.weights[kw][route % WeightStages], packet * 2);

        if (!LoadAllRoutes && route < 2) {
            kw_sync();
            if (mw == 0 && lane == 0) load_b(storage.weights[kw][route & 1], (route + 2) * H + k_base);
            cute::cp_async_fence();
        }

        float r[16];
        if (route < 3) {
            #pragma unroll
            for (int packet = 0; packet < 2; ++packet) {
                uint32_t packed[4];
                cute::PPU0015_TSM_LD_SWZL<float, 32, KSub / 2, false, false, 1>::copy(
                    packed, inputs[route], packet * 8, row_in_half);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = packet * 8 + (j >> 1) * 4 + (j & 1);
                    r[i] = __uint_as_float(packed[j] << 16);
                    r[i + 2] = __uint_as_float(packed[j] & 0xffff0000u);
                }
            }
        } else {
            #pragma unroll
            for (int packet = 0; packet < 2; ++packet) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t v = next_route_a[packet * 4 + j];
                    const int i = packet * 8 + (j >> 1) * 4 + (j & 1);
                    r[i] = __uint_as_float(v << 16);
                    r[i + 2] = __uint_as_float(v & 0xffff0000u);
                }
            }
        }
        if (route == 2) {
            #pragma unroll
            for (int packet = 0; packet < 2; ++packet)
                cute::PPU0015_TSM_LD_SWZL<float, 32, KSub / 2, false, false, 1>::copy(
                    next_route_a + packet * 4, inputs[3], packet * 8, row_in_half);
        }

        #pragma unroll
        for (int packet = 0; packet < 2; ++packet)
            manual_lifetime_drain_n24(acc, reinterpret_cast<const uint32_t*>(r + packet * 8), b_packet[packet]);

        if (!LoadAllRoutes && route < 2) {
            if (mw == 0 && route == 1) cute::cp_async_wait<1>();
            kw_sync();
        }
        if (route == 2) {
            #pragma unroll
            for (int z = 0; z < 8; z += 2) {
                const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&delayed_u)[z >> 1]);
                usq[1] = fmaf(v.x, v.x, usq[1]);
                usq[1] = fmaf(v.y, v.y, usq[1]);
            }
            tix::st_global_cg_v4(y_row_base[1] + k_base + k_off, delayed_u);
        }
    }

    // Reduce the 5 K-warps in SMEM, then write 128B-aligned [t][split][32] Mix and [t][split] Norm partials.
    float* p = a.partials + (int64_t(mb) * TileM * S + split) * DecPStride;
    float* p_usq = a.partials + tokens_pad * S * DecPStride;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int row = mw * 16 + (i & 1) * 8 + (lane >> 2);
        const int c = (i >> 1) * 8 + (lane & 3) * 2;
        kw_red[kw][row][c] = acc[i * 2];
        kw_red[kw][row][c + 1] = acc[i * 2 + 1];
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float ss = sq[i], uu = usq[i];
        #pragma unroll
        for (int d = 2; d >= 1; d >>= 1) {
            ss += __shfl_xor_sync(0xffffffff, ss, d);
            uu += __shfl_xor_sync(0xffffffff, uu, d);
        }
        if ((lane & 3) == 0) {
            const int row = mw * 16 + i * 8 + (lane >> 2);
            kw_red[kw][row][24] = ss;
            kw_red[kw][row][25] = uu;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < TileM * 8; idx += Threads) {
        const int row = idx >> 3;
        const int c_slot = idx & 7;
        if (c_slot < 7) {
            const int col = c_slot << 2;
            uint4 raw[KWarps];
            #pragma unroll
            for (int k_i = 0; k_i < KWarps; ++k_i)
                cutlass::arch::shared_load<16>(&raw[k_i], static_cast<uint32_t>(__cvta_generic_to_shared(&kw_red[k_i][row][col])));
            float4 sum = *reinterpret_cast<const float4*>(&raw[0]);
            #pragma unroll
            for (int k_i = 1; k_i < KWarps; ++k_i) {
                const float4 val = *reinterpret_cast<const float4*>(&raw[k_i]);
                sum.x += val.x;
                sum.y += val.y;
                sum.z += val.z;
                sum.w += val.w;
            }
            if (c_slot < 6) {
                tix::st_global_cg_v4(p + row * DecRowStride + col, *reinterpret_cast<const uint4*>(&sum));
            } else {
                __stcg(p + row * DecRowStride + 24, sum.x);
                const int t = mb * TileM + row;
                if (!TailRows || t < tokens) __stcg(p_usq + int64_t(t) * S + split, sum.y);
            }
        }
    }

    const uint64_t phase_target = phase_barrier_arrive_cg_u64<S>(a.counters, tid, mb);

    // Shared weight[H] across FinishGroups; for TileM==16 (5 warps), splits 0..15 do Norm and 16..31 do Mix!
    constexpr bool SplitNormMix = (TileM == 16);
    constexpr int FinishGroups = (TileM + 31) / 32; // 1(TM16/32), 2(TM48/64), 3(TM80/96)
    constexpr int FinishWarps = (TileM == 48) ? 7 : (Warps / FinishGroups);
    const int finish_group = FinishGroups == 1 ? 0 : min(FinishGroups - 1, warp / FinishWarps);
    const int row_in_tile = SplitNormMix ? (split & 15) : (finish_group * S + split);
    constexpr int NormWarps = StoreFP8 && PerTokenFP8 ? 5 : 4;
    constexpr int NormThreads = NormWarps * 32;
    constexpr int MixWarps = (TileM == 48) ? 2 : 4;
    constexpr int PackStride = NormThreads * 8;
    static_assert(H % PackStride == 0, "H must be divisible by PackStride");
    constexpr int Packs = H / PackStride;
    struct __align__(1024) GroupFinishBuf {
        uint4 buf[Packs][NormThreads];  // 10,240 B
        float warp_sum;
        uint32_t warp_amax[NormWarps];
        uint32_t fp4_sf[H / 128];       //    160 B
        float mix_smem[MixWarps][32];
    };
    struct __align__(1024) SharedFinishStorage {
        __ppu_bfloat16 weight[H];       // 10,240 B (loaded ONCE and shared across ALL FinishGroups!)
        GroupFinishBuf grp[FinishGroups];
    };
    static_assert(sizeof(SharedFinishStorage) <= sizeof(DecodeStorage),
                  "SharedFinishStorage exceeds DecodeStorage");
    auto& sfs = *reinterpret_cast<SharedFinishStorage*>(&storage);
    auto& fst = sfs.grp[finish_group];

    const int finish_warp = FinishGroups == 1 ? warp : ((warp < FinishGroups * FinishWarps) ? (warp % FinishWarps) : FinishWarps);
    const int finish_tid = FinishGroups == 1 ? tid : finish_warp * 32 + lane;
    const bool is_norm = SplitNormMix ? (split < 16 && finish_warp < NormWarps) : (finish_warp < NormWarps);
    const bool is_mix  = SplitNormMix ? (split >= 16 && finish_warp < MixWarps)
                                      : (finish_warp >= NormWarps && finish_warp < NormWarps + MixWarps);
    // Load shared weight[H] collaboratively across ALL threads OVERLAPPED with barrier wait!
    if (!SplitNormMix || split < 16) {
        for (int pos = tid * 8; pos < H; pos += Threads * 8)
            primitives::cp_async_16(sfs.weight + pos, a.weight + pos, true);
    }
    cute::cp_async_fence();
    phase_barrier_wait_cg_async_u64(a.counters, tid, mb, phase_target);

    if (is_norm) {
        if constexpr (TileM % 32 != 0) { if (row_in_tile >= TileM) return; }
        const int norm_t = mb * TileM + row_in_tile;
        const bool norm_valid = !TailRows || norm_t < tokens;
        if constexpr (TailRows) { if (!norm_valid) return; }
        const int safe_t = norm_valid ? norm_t : (tokens - 1);
        auto* norm_y_row = a.y + int64_t(safe_t) * H;
        if (finish_warp == 0 && lane == 0) {
            primitives::tc02::aiu_copy_row_bf16<H>(&fst.buf[0][0], norm_y_row);
        }
        cute::cp_async_fence();

        float usq_local = 0.f;
        if (finish_tid < S / 4) {
            const float* up = p_usq + int64_t(safe_t) * S + finish_tid * 4;
            usq_local = (__ldcg(up) + __ldcg(up + 1)) + (__ldcg(up + 2) + __ldcg(up + 3));
        }
        #pragma unroll
        for (int shift = (S / 4) / 2; shift >= 1; shift >>= 1)
            usq_local += __shfl_xor_sync(0xffffffff, usq_local, shift);
        if (finish_tid == 0) fst.warp_sum = usq_local;
        cute::cp_async_wait<0>();
        asm volatile("" ::: "memory");
        if constexpr (FinishGroups == 1) asm volatile("ppu.bar.sync 1, %0;" :: "r"(NormThreads) : "memory");
        else asm volatile("ppu.bar.sync %0, %1;" :: "r"(1 + 2 * finish_group), "r"(NormThreads) : "memory");

        float inverse = rsqrtf(fmaf(fst.warp_sum, 1.f / float(H), a.norm_eps));
        asm volatile("" : "+f"(inverse));
        const float norm_scale = a.norm_scale;
        uint32_t token_amax = 0;
        uint32_t sf_reg = 0;
        const int lane_pair = lane >> 1;
        const int sf_src_lane = (lane & 1) << 4;
        uint4 norm_out[PerTokenFP8 ? Packs : 1];
        #pragma unroll
        for (int pack = 0; pack < Packs; ++pack) {
            const int h = pack * PackStride + finish_tid * 8;
            const uint4 u_vec = fst.buf[pack][finish_tid];
            const uint4 w_vec = *reinterpret_cast<const uint4*>(sfs.weight + h);
            const auto* uv = reinterpret_cast<const __ppu_bfloat162*>(&u_vec);
            const auto* wv = reinterpret_cast<const __ppu_bfloat162*>(&w_vec);
            uint4 output;
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                const float2 u = DG_BF1622FLOAT2(uv[z]);
                const float2 w = DG_BF1622FLOAT2(wv[z]);
                reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                    DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                          __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
            }
            if constexpr (PerTokenFP8) {
                const uint32_t local_amax = bf16x8_amax_u16(output);
                if constexpr (StoreFP4) {
                    uint32_t fp4_word, sf_word;
                    quantize_mxfp4_word(output, local_amax, fp4_word, sf_word);
                    if constexpr (StoreBF16) {
                        if (norm_valid) {
                            st_dec_out_v4<!(TileM == 16 && TailRows)>(norm_y_row + h, output);
                        }
                    }
                    if (norm_valid) {
                        st_dec_out_u32<!(TileM == 16 && TailRows)>(a.y_fp4 + int64_t(norm_t) * (H / 2) + (h >> 1), fp4_word);
                    }
                    const uint32_t sf_src = __shfl_sync(0xffffffff, sf_word, sf_src_lane);
                    sf_reg = (lane_pair == pack) ? sf_src : sf_reg;
                } else {
                    if constexpr (StoreBF16) {
                        if (norm_valid) {
                            st_dec_out_v4<!(TileM == 16 && TailRows)>(norm_y_row + h, output);
                        }
                    }
                }
                token_amax = max(token_amax, local_amax);
                norm_out[pack] = output;
            } else if constexpr (StoreBF16 && !StoreFP8 && !StoreFP4) {
                if (norm_valid) {
                    st_dec_out_v4<!(TileM == 16 && TailRows)>(norm_y_row + h, output);
                }
            } else if constexpr (!StoreFP8 && StoreFP4) {
                uint32_t fp4_word, sf_word;
                quantize_mxfp4_word(output, bf16x8_amax_u16(output), fp4_word, sf_word);
                if constexpr (StoreBF16) {
                    if (norm_valid) {
                        st_dec_out_v4<!(TileM == 16 && TailRows)>(norm_y_row + h, output);
                    }
                }
                if (norm_valid) {
                    *reinterpret_cast<uint32_t*>(a.y_fp4 + int64_t(norm_t) * (H / 2) + (h >> 1)) = fp4_word;
                }
                const uint32_t sf_src = __shfl_sync(0xffffffff, sf_word, sf_src_lane);
                sf_reg = (lane_pair == pack) ? sf_src : sf_reg;
            } else {
                token_amax = max(token_amax, store_norm<H, StoreBF16, StoreFP8, SFBlockM, 1, PerTokenFP8, false, StoreFP4>(
                    a, &output, norm_t, h, norm_y_row + h, norm_valid));
            }
        }
        if constexpr (StoreFP4 && !PerTokenFP8 && !StoreFP8) {
            if (lane < 2 * Packs) fst.fp4_sf[(lane >> 1) * (NormWarps * 2) + finish_warp * 2 + (lane & 1)] = sf_reg;
            if constexpr (FinishGroups == 1) asm volatile("ppu.bar.sync 2, %0;" :: "r"(NormThreads) : "memory");
            else asm volatile("ppu.bar.sync %0, %1;" :: "r"(2 + 2 * finish_group), "r"(NormThreads) : "memory");
            if (norm_valid && finish_tid < 40) {
                a.y_fp4_sf[int64_t(norm_t) * (H / 128) + finish_tid] = fst.fp4_sf[finish_tid];
            }
        }
        if constexpr (PerTokenFP8) {
            if constexpr (StoreFP4) {
                if (lane < 2 * Packs) fst.fp4_sf[(lane >> 1) * (NormWarps * 2) + finish_warp * 2 + (lane & 1)] = sf_reg;
            }
            #pragma unroll
            for (int shift = 1; shift < 32; shift <<= 1)
                token_amax = max(token_amax, __shfl_xor_sync(0xffffffff, token_amax, shift));
            if (lane == 0) fst.warp_amax[finish_warp] = token_amax;
            if constexpr (FinishGroups == 1) asm volatile("ppu.bar.sync 2, %0;" :: "r"(NormThreads) : "memory");
            else asm volatile("ppu.bar.sync %0, %1;" :: "r"(2 + 2 * finish_group), "r"(NormThreads) : "memory");
            if (norm_valid) {
                if constexpr (StoreFP4) {
                    if (finish_tid < 40) tix::st_global_cs_u32(a.y_fp4_sf + int64_t(norm_t) * (H / 128) + finish_tid, fst.fp4_sf[finish_tid]);
                }
                uint32_t amax = max(max(fst.warp_amax[0], fst.warp_amax[1]),
                                    max(fst.warp_amax[2], fst.warp_amax[3]));
                if constexpr (NormWarps == 5) amax = max(amax, fst.warp_amax[4]);
                float scale, fp8_inv;
                compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(amax)), scale, fp8_inv);
                if (finish_tid == 0)
                    reinterpret_cast<float*>(a.primary_sf)[int64_t(norm_t) * a.sf_stride_token] = scale;
                uint8_t* dst = a.y_fp8 + int64_t(norm_t) * H + finish_tid * 8;
                #pragma unroll
                for (int pack = 0; pack < Packs; ++pack) {
                    const uint4 in = norm_out[pack];
                    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&in);
                    uint2 packed;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float2 lo = DG_BF1622FLOAT2(pairs[i * 2]);
                        const float2 hi = DG_BF1622FLOAT2(pairs[i * 2 + 1]);
                        reinterpret_cast<uint32_t*>(&packed)[i] = __hg_fp8x4_e4m3(
                            make_float4(lo.x * fp8_inv, lo.y * fp8_inv, hi.x * fp8_inv, hi.y * fp8_inv)).__x;
                    }
                    st_dec_out_v2<!(TileM == 16 && TailRows)>(dst + pack * PackStride, packed);
                }
            }
        }
    } else if (is_mix) {
        const int mix_w = SplitNormMix ? finish_warp : (finish_warp - NormWarps);
        if constexpr (TileM % 32 != 0) { if (row_in_tile >= TileM) return; }
        const int mt = mb * TileM + row_in_tile;
        const bool m_valid = !TailRows || mt < tokens;
        if constexpr (TailRows) { if (!m_valid) return; }
        const int safe_row = m_valid ? row_in_tile : 0;
        constexpr int SplitsPerWarp = S / MixWarps; // 8
        const float* mp_w = a.partials + (int64_t(mb * TileM + safe_row) * S + mix_w * SplitsPerWarp) * DecPStride;
        float cur[SplitsPerWarp];
        #pragma unroll
        for (int j = 0; j < SplitsPerWarp; ++j)
            if (lane < 25) cur[j] = __ldcg(mp_w + j * DecPStride + lane);
        float mix_v = 0.f;
        #pragma unroll
        for (int j = 0; j < SplitsPerWarp; ++j)
            if (lane < 25) mix_v += cur[j];
        if (mix_w > 0 && lane < 25) fst.mix_smem[mix_w][lane] = mix_v;
        if constexpr (FinishGroups == 1) asm volatile("ppu.bar.sync 7, 128;" ::: "memory");
        else if constexpr (MixWarps == 2) asm volatile("ppu.bar.sync %0, 64;" :: "r"(7 + finish_group) : "memory");
        else asm volatile("ppu.bar.sync %0, 128;" :: "r"(7 + finish_group) : "memory");
        if (mix_w == 0 && m_valid) {
            if (lane < 25) {
                #pragma unroll
                for (int w = 1; w < MixWarps; ++w) mix_v += fst.mix_smem[w][lane];
            }
            const float sq_tot = __shfl_sync(0xffffffff, mix_v, 24);
            const float scale = rsqrtf(fmaf(sq_tot, 1.f / float(4 * H), a.hc_eps));
            float c = fmaf(__shfl_sync(0xffffffff, mix_v, lane < 16 ? lane + 8 : 0) * scale,
                           a.scales[2], a.bases[lane < 16 ? lane + 8 : 0]);
            if (lane < 8) {
                const float val = fmaf(mix_v * scale, a.scales[lane >= 4], a.bases[lane]);
                const float sig = __ppu_sgmdf(val);
                if (lane < 4) a.new_pre[mt * 4 + lane] = sig + a.pre_eps;
                else a.new_post[mt * 4 + lane - 4] = sig * a.post_scale;
            }
            float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            c = expf(c - mx);
            float sum = c + __shfl_xor_sync(0xffffffff, c, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            c = fmaf(c, __ppu_rcpf(sum), a.sink_eps);
            sum = c + __shfl_xor_sync(0xffffffff, c, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
            c = c * __ppu_rcpf(sum + a.sink_eps);
            #pragma unroll
            for (int iter = 1; iter < Iters; ++iter) {
                sum = c + __shfl_xor_sync(0xffffffff, c, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                c = c * __ppu_rcpf(sum + a.sink_eps);
                sum = c + __shfl_xor_sync(0xffffffff, c, 4);
                sum += __shfl_xor_sync(0xffffffff, sum, 8);
                c = c * __ppu_rcpf(sum + a.sink_eps);
            }
            if (lane < 16) a.new_comb[mt * 16 + lane] = c;
        }
    }
    }
#endif
}

// Cooperative TileM=64 shifted compact-K kernel (H=5120, Iters=20, 4 warps = 128 threads, 28 KB SMEM).
// Halves fn weight reads vs TileM=32, uses write-through global stores for new_residual and final Norm outputs,
// overlaps 4-route fn bulk loads with route-3 MMA and next-tile Mix, and runs 1-shot parallel 2-warp/token Norm
// (sharing one SMEM weight load across 2 tokens per CTA) alongside 1-warp or 2-warp Mix+Sinkhorn.
template<int H, int S, int Iters, bool TailRows,
         bool StoreBF16, bool StoreFP8, int SFBlockM, bool PerTokenFP8, bool StoreFP4=false>
__device__ __forceinline__ void ppu0015_mega_mhc_decode_tm64_device(Args a) {
    static_assert(H == 5120 && Iters == 20 && S >= 48 && S <= 160,
                  "ppu0015_mega_mhc_decode_tm64_device expects H=5120, Iters=20, 48<=S<=160");
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    constexpr int TileM = 64;
    constexpr int Warps = 4;
    constexpr int Threads = 128;
    constexpr int K = 32;
    constexpr int TotalK = H / K; // 160
    constexpr int BCubeStride = 24 * 32;
    constexpr int ASwizzle = 1;
    constexpr int PStride = 25;
    constexpr bool WarpLocalResidual = StoreFP8 && PerTokenFP8;
    constexpr bool LowSplitOpt = (S <= 84) && WarpLocalResidual;
    constexpr int ResidualRows = WarpLocalResidual ? 16 : TileM;

    struct __align__(1024) HighMStorage {
        float weights[LowSplitOpt ? 2 : 1][4][BCubeStride]; // 12,288 or 24,576 B
        __ppu_bfloat16 inputs[TileM / ResidualRows][4][ResidualRows * K]; // 16,384 B
    };                                         // 28,672 or 40,960 B (<= 42.67 KB -> 6 CTAs/CU)
    __shared__ __align__(1024) HighMStorage storage;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tokens = a.tokens;
    const int mb = int(blockIdx.x);
    const int split = int(blockIdx.y);
    const int64_t tokens_pad = int64_t((tokens + 63) / 64) * 64;
    auto* padding = reinterpret_cast<__ppu_bfloat16*>(a.partials + tokens_pad * S * (PStride + 1));
    const int k_off = (lane & 3) * 8;
    const int residual_group = WarpLocalResidual ? warp : 0;
    auto& inputs = storage.inputs[residual_group];
    const int row_in_half = WarpLocalResidual ? 0 : warp * 16;
    const bool issue_residual = WarpLocalResidual ? lane == 0 : tid == 0;
    const bool residual_warp = WarpLocalResidual || warp == 0;

    constexpr int q = TotalK / S;
    constexpr int r_rem = TotalK % S;
    int begin_k, end_k;
    if constexpr (r_rem == 0) {
        begin_k = split * q;
        end_k = begin_k + q;
    } else {
        if (split < r_rem) { begin_k = split * (q + 1); end_k = begin_k + q + 1; }
        else { begin_k = r_rem * (q + 1) + (split - r_rem) * q; end_k = begin_k + q; }
    }
    const int kt = end_k - begin_k;

    auto load_b_quad = [&](float* dest, int k_col) { primitives::tc02::aiu_load_fn_quad_f32<H>(dest, a.fn, k_col); };
    auto load_res_quad = [&](int k_col) { primitives::tc02::aiu_load_res_quad_bf16<H, ResidualRows, K, ASwizzle>(inputs[0], a.residual, tokens, k_col, mb * TileM + residual_group * ResidualRows); };

    auto sync_residual = [] {
        if constexpr (WarpLocalResidual) __syncwarp();
        else __syncthreads();
    };
    if (issue_residual) load_res_quad(begin_k * K);
    if (residual_warp) cute::cp_async_fence();
    if (tid == 32) load_b_quad(storage.weights[0][0], begin_k * K);
    if (warp == 1) cute::cp_async_fence();

    float acc[12] = {}, sq[2] = {}, usq[2] = {};

    if constexpr (LowSplitOpt) {
        // Low-register double-buffered fn path for S<=84 (M=97..256): 160 VRegs, 0 stack, 6 CTAs/CU.
        float4 res_pre[2], res_post[2], res_comb[2][4];
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int t = mb * TileM + warp * 16 + part * 8 + (lane >> 2);
            if (!TailRows || t < tokens) {
                res_pre[part] = *reinterpret_cast<const float4*>(a.pre + t * 4);
                res_post[part] = *reinterpret_cast<const float4*>(a.post + t * 4);
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    res_comb[part][j] = *reinterpret_cast<const float4*>(a.comb + t * 16 + j * 4);
            } else {
                res_pre[part] = make_float4(0, 0, 0, 0);
                res_post[part] = make_float4(0, 0, 0, 0);
                #pragma unroll
                for (int j = 0; j < 4; ++j) res_comb[part][j] = make_float4(0, 0, 0, 0);
            }
        }

        uint4 x_preload[2];
        auto load_x_v4 = [&](int k_col) {
            #pragma unroll
            for (int xp = 0; xp < 2; ++xp) {
                const int t = mb * TileM + warp * 16 + xp * 8 + (lane >> 2);
                x_preload[xp] = (!TailRows || t < tokens)
                    ? *reinterpret_cast<const uint4*>(a.x + int64_t(t) * H + k_col + k_off)
                    : make_uint4(0, 0, 0, 0);
            }
        };
        load_x_v4(begin_k * K);

        #pragma unroll 1
        for (int ki = 0; ki < kt; ++ki) {
            const int k_base = (begin_k + ki) * K;
            if (ki == 0 && warp == 1) cute::cp_async_wait<1>();
            else cute::cp_async_wait<0>();
            __syncwarp();

            uint4 delayed_u;
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int row = part * 8 + (lane >> 2);
                const int t = mb * TileM + warp * 16 + row;
                const bool valid = !TailRows || t < tokens;
                const int off = row * K + (k_off ^ (((row >> 1) & 3) * 8));
                const uint4 x_cur = x_preload[part];
                const float* pre_f = reinterpret_cast<const float*>(&res_pre[part]);
                const float* post_f = reinterpret_cast<const float*>(&res_post[part]);
                const float* comb_f = reinterpret_cast<const float*>(res_comb[part]);

                uint4 old_v[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    old_v[j] = *reinterpret_cast<const uint4*>(inputs[j] + off);

                uint4 packed_r[4];
                #pragma unroll
                for (int z = 0; z < 8; z += 2) {
                    float old[5][2];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&old_v[j])[z >> 1]);
                        old[j][0] = f2.x; old[j][1] = f2.y;
                    }
                    {
                        const float2 f2 = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&x_cur)[z >> 1]);
                        old[4][0] = f2.x; old[4][1] = f2.y;
                    }
                    #pragma unroll
                    for (int route = 0; route < 4; ++route) {
                        const float post = post_f[route];
                        float v0 = old[4][0] * post, v1 = old[4][1] * post;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float c = comb_f[j * 4 + route];
                            v0 = fmaf(old[j][0], c, v0);
                            v1 = fmaf(old[j][1], c, v1);
                        }
                        reinterpret_cast<__ppu_bfloat162*>(&packed_r[route])[z >> 1] = DG_FLOATS2BF162_RN(v0, v1);
                    }
                }

                float u[8] = {};
                #pragma unroll
                for (int route = 0; route < 4; ++route) {
                    const float pre = pre_f[route];
                    #pragma unroll
                    for (int z = 0; z < 8; z += 2) {
                        const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&packed_r[route])[z >> 1]);
                        sq[part] = fmaf(v.x, v.x, sq[part]);
                        sq[part] = fmaf(v.y, v.y, sq[part]);
                        u[z] = fmaf(v.x, pre, u[z]);
                        u[z + 1] = fmaf(v.y, pre, u[z + 1]);
                    }
                    const uint4 v = packed_r[route];
                    const uint4 matrix_packed = make_uint4(
                        __byte_perm(v.x, v.z, 0x5410), __byte_perm(v.x, v.z, 0x7632),
                        __byte_perm(v.y, v.w, 0x5410), __byte_perm(v.y, v.w, 0x7632));
                    cutlass::arch::shared_store<16>(
                        static_cast<uint32_t>(__cvta_generic_to_shared(inputs[route] + off)),
                        &matrix_packed);
                    if (valid) tix::st_global_wt_v4(a.new_residual + int64_t(t) * (4 * H) + route * H + k_base + k_off, v);
                }

                uint4 packed_u;
                #pragma unroll
                for (int z = 0; z < 8; z += 2)
                    reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z >> 1] = DG_FLOATS2BF162_RN(u[z], u[z + 1]);
                if (part == 1) {
                    delayed_u = packed_u;
                } else {
                    #pragma unroll
                    for (int z = 0; z < 8; z += 2) {
                        const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&packed_u)[z >> 1]);
                        usq[0] = fmaf(v.x, v.x, usq[0]);
                        usq[0] = fmaf(v.y, v.y, usq[0]);
                    }
                    if (valid) *reinterpret_cast<uint4*>(a.y + int64_t(t) * H + k_base + k_off) = packed_u;
                }
            }

            if (ki == 0 && warp == 1) cute::cp_async_wait<0>();
            __syncthreads();
            const int wbuf = ki & 1;

            uint32_t next_route_a[8];
            #pragma unroll
            for (int route = 0; route < 4; ++route) {
                if (route == 0 && ki + 1 < kt) {
                    if (tid == 32) load_b_quad(storage.weights[wbuf ^ 1][0], (begin_k + ki + 1) * K);
                    if (warp == 1) cute::cp_async_fence();
                    load_x_v4((begin_k + ki + 1) * K);
                }
                if (route == 2) {
                    #pragma unroll
                    for (int packet = 0; packet < 2; ++packet)
                        cute::PPU0015_TSM_LD_SWZL<float, TileM, K / 2, false, false, 1>::copy(
                            next_route_a + packet * 4, inputs[3], packet * 8, 0);
                }
                uint32_t b_pkt[12];
                manual_lifetime_load_n24<BCubeStride>(b_pkt, storage.weights[wbuf][route], 0);
                #pragma unroll
                for (int packet = 0; packet < 2; ++packet) {
                    float r[8];
                    if (route < 3) {
                        uint32_t packed[4];
                        cute::PPU0015_TSM_LD_SWZL<float, TileM, K / 2, false, false, 1>::copy(
                            packed, inputs[route], packet * 8, 0);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int i = (j >> 1) * 4 + (j & 1);
                            r[i] = __uint_as_float(packed[j] << 16);
                            r[i + 2] = __uint_as_float(packed[j] & 0xffff0000u);
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int i = (j >> 1) * 4 + (j & 1);
                            r[i] = __uint_as_float(next_route_a[packet * 4 + j] << 16);
                            r[i + 2] = __uint_as_float(next_route_a[packet * 4 + j] & 0xffff0000u);
                        }
                    }
                    if (packet == 0) {
                        uint32_t b_nxt[12];
                        manual_lifetime_advance_n24<BCubeStride>(acc, reinterpret_cast<const uint32_t*>(r), b_pkt, b_nxt, storage.weights[wbuf][route], 2);
                        #pragma unroll
                        for (int k = 0; k < 12; ++k) b_pkt[k] = b_nxt[k];
                    } else {
                        manual_lifetime_drain_n24(acc, reinterpret_cast<const uint32_t*>(r), b_pkt);
                    }
                }
                if (route == 2 && ki + 1 < kt) {
                    __syncwarp();
                    if (lane == 0) load_res_quad((begin_k + ki + 1) * K);
                    cute::cp_async_fence();
                }
            }

            {
                const int t1 = mb * TileM + warp * 16 + 8 + (lane >> 2);
                #pragma unroll
                for (int z = 0; z < 8; z += 2) {
                    const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&delayed_u)[z >> 1]);
                    usq[1] = fmaf(v.x, v.x, usq[1]);
                    usq[1] = fmaf(v.y, v.y, usq[1]);
                }
                if (!TailRows || t1 < tokens) *reinterpret_cast<uint4*>(a.y + int64_t(t1) * H + k_base + k_off) = delayed_u;
            }
        }
    } else {
        float4 res_pre[2], res_post[2], res_comb[2][4];
        __ppu_bfloat16* res_row_base[2];
        __ppu_bfloat16* y_row_base[2];
        const __ppu_bfloat16* x_row_base[2];
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int row = warp * 16 + part * 8 + (lane >> 2);
            const int t = mb * TileM + row;
            if (!TailRows || t < tokens) {
                res_pre[part] = *reinterpret_cast<const float4*>(a.pre + t * 4);
                res_post[part] = *reinterpret_cast<const float4*>(a.post + t * 4);
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    res_comb[part][j] = *reinterpret_cast<const float4*>(a.comb + t * 16 + j * 4);
                res_row_base[part] = a.new_residual + int64_t(t) * (4 * H);
                y_row_base[part] = a.y + int64_t(t) * H;
                x_row_base[part] = a.x + int64_t(t) * H;
            } else {
                res_pre[part] = make_float4(0, 0, 0, 0);
                res_post[part] = make_float4(0, 0, 0, 0);
                #pragma unroll
                for (int j = 0; j < 4; ++j) res_comb[part][j] = make_float4(0, 0, 0, 0);
                res_row_base[part] = padding + int64_t(t - tokens) * (5 * H);
                y_row_base[part] = padding + int64_t(t - tokens) * (5 * H) + 4 * H;
                x_row_base[part] = padding + int64_t(t - tokens) * (5 * H) + 4 * H;
            }
        }

        uint4 x_preload[2];
        auto load_x = [&](int k_col) {
            #pragma unroll
            for (int xp = 0; xp < 2; ++xp) {
                const int row = warp * 16 + xp * 8 + (lane >> 2);
                const int t = mb * TileM + row;
                x_preload[xp] = (!TailRows || t < tokens)
                    ? *reinterpret_cast<const uint4*>(x_row_base[xp] + k_col + k_off)
                    : make_uint4(0, 0, 0, 0);
            }
        };
        if constexpr (WarpLocalResidual) load_x(begin_k * K);

        #pragma unroll 1
        for (int ki = 0; ki < kt; ++ki) {
            const int k_base = (begin_k + ki) * K;
            if constexpr (!WarpLocalResidual) load_x(k_base);
            if (residual_warp) {
                if (WarpLocalResidual && warp == 1) cute::cp_async_wait<1>();
                else cute::cp_async_wait<0>();
            }
            sync_residual();

            uint4 delayed_u;
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int row = warp * 16 + part * 8 + (lane >> 2);
                const int off = (row % ResidualRows) * K + (k_off ^ (((row >> 1) & 3) * 8));
                const uint4 x_cur = x_preload[part];
                const float* pre_f = reinterpret_cast<const float*>(&res_pre[part]);
                const float* post_f = reinterpret_cast<const float*>(&res_post[part]);
                const float* comb_f = reinterpret_cast<const float*>(res_comb[part]);

                uint4 old_v[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    old_v[j] = *reinterpret_cast<const uint4*>(inputs[j] + off);

                uint4 packed_r[4];
                #pragma unroll
                for (int z = 0; z < 8; z += 2) {
                    float old[5][2];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&old_v[j])[z >> 1]);
                        old[j][0] = f2.x; old[j][1] = f2.y;
                    }
                    {
                        const float2 f2 = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&x_cur)[z >> 1]);
                        old[4][0] = f2.x; old[4][1] = f2.y;
                    }
                    #pragma unroll
                    for (int route = 0; route < 4; ++route) {
                        const float post = post_f[route];
                        float v0 = old[4][0] * post, v1 = old[4][1] * post;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float c = comb_f[j * 4 + route];
                            v0 = fmaf(old[j][0], c, v0);
                            v1 = fmaf(old[j][1], c, v1);
                        }
                        reinterpret_cast<__ppu_bfloat162*>(&packed_r[route])[z >> 1] = DG_FLOATS2BF162_RN(v0, v1);
                    }
                }

                __ppu_bfloat16* res_out = res_row_base[part] + k_base + k_off;
                float u[8] = {};
                #pragma unroll
                for (int route = 0; route < 4; ++route) {
                    const float pre = pre_f[route];
                    #pragma unroll
                    for (int z = 0; z < 8; z += 2) {
                        const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&packed_r[route])[z >> 1]);
                        sq[part] = fmaf(v.x, v.x, sq[part]);
                        sq[part] = fmaf(v.y, v.y, sq[part]);
                        u[z] = fmaf(v.x, pre, u[z]);
                        u[z + 1] = fmaf(v.y, pre, u[z + 1]);
                    }
                    const uint4 v = packed_r[route];
                    const uint4 matrix_packed = make_uint4(
                        __byte_perm(v.x, v.z, 0x5410), __byte_perm(v.x, v.z, 0x7632),
                        __byte_perm(v.y, v.w, 0x5410), __byte_perm(v.y, v.w, 0x7632));
                    cutlass::arch::shared_store<16>(
                        static_cast<uint32_t>(__cvta_generic_to_shared(inputs[route] + off)),
                        &matrix_packed);
                    tix::st_global_wt_v4(res_out + route * H, v);
                }

                uint4 packed_u;
                #pragma unroll
                for (int z = 0; z < 8; z += 2)
                    reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z >> 1] = DG_FLOATS2BF162_RN(u[z], u[z + 1]);
                if (part == 1) {
                    delayed_u = packed_u;
                } else {
                    #pragma unroll
                    for (int z = 0; z < 8; z += 2) {
                        const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&packed_u)[z >> 1]);
                        usq[0] = fmaf(v.x, v.x, usq[0]);
                        usq[0] = fmaf(v.y, v.y, usq[0]);
                    }
                    *reinterpret_cast<uint4*>(y_row_base[0] + k_base + k_off) = packed_u;
                }
            }

            if (warp == 1) cute::cp_async_wait<0>();
            __syncthreads();

            uint32_t next_route_a[8];
            #pragma unroll
            for (int route = 0; route < 4; ++route) {
                uint32_t b_packet[2][12];
                #pragma unroll
                for (int packet = 0; packet < 2; ++packet)
                    manual_lifetime_load_n24<BCubeStride>(b_packet[packet], storage.weights[0][route], packet * 2);

                if constexpr (WarpLocalResidual) {
                    if (route == 0 && ki + 1 < kt) load_x((begin_k + ki + 1) * K);
                }

                if (route == 3 && ki + 1 < kt) {
                    __syncthreads();
                    if (tid == 32) load_b_quad(storage.weights[0][0], (begin_k + ki + 1) * K);
                    if (warp == 1) cute::cp_async_fence();
                }

                float r[16];
                if (route < 3) {
                    #pragma unroll
                    for (int packet = 0; packet < 2; ++packet) {
                        uint32_t packed[4];
                        cute::PPU0015_TSM_LD_SWZL<float, TileM, K / 2, false, false, 1>::copy(
                            packed, inputs[route], packet * 8, row_in_half);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int i = packet * 8 + (j >> 1) * 4 + (j & 1);
                            r[i] = __uint_as_float(packed[j] << 16);
                            r[i + 2] = __uint_as_float(packed[j] & 0xffff0000u);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int packet = 0; packet < 2; ++packet) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int i = packet * 8 + (j >> 1) * 4 + (j & 1);
                            r[i] = __uint_as_float(next_route_a[packet * 4 + j] << 16);
                            r[i + 2] = __uint_as_float(next_route_a[packet * 4 + j] & 0xffff0000u);
                        }
                    }
                }

                if (route == 2) {
                    #pragma unroll
                    for (int packet = 0; packet < 2; ++packet)
                        cute::PPU0015_TSM_LD_SWZL<float, TileM, K / 2, false, false, 1>::copy(
                            next_route_a + packet * 4, inputs[3], packet * 8, row_in_half);
                    if (ki + 1 < kt) {
                        sync_residual();
                        if (issue_residual) load_res_quad((begin_k + ki + 1) * K);
                        if (residual_warp) cute::cp_async_fence();
                    }
                }

                #pragma unroll
                for (int packet = 0; packet < 2; ++packet)
                    manual_lifetime_drain_n24(acc, reinterpret_cast<const uint32_t*>(r + packet * 8), b_packet[packet]);

                if (route == 2) {
                    #pragma unroll
                    for (int z = 0; z < 8; z += 2) {
                        const float2 v = DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&delayed_u)[z >> 1]);
                        usq[1] = fmaf(v.x, v.x, usq[1]);
                        usq[1] = fmaf(v.y, v.y, usq[1]);
                    }
                    *reinterpret_cast<uint4*>(y_row_base[1] + k_base + k_off) = delayed_u;
                }
            }
        }
    }

    // Write coalesced [mb][split][64][25] Mix partials and contiguous [t][split] Norm partials.
    float* p = a.partials + (int64_t(mb) * S + split) * TileM * PStride;
    float* p_usq = a.partials + tokens_pad * S * PStride;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int row = warp * 16 + (i & 1) * 8 + (lane >> 2);
        const int c = (i >> 1) * 8 + (lane & 3) * 2;
        p[row * PStride + c] = acc[i * 2];
        p[row * PStride + c + 1] = acc[i * 2 + 1];
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float ss = sq[i], uu = usq[i];
        #pragma unroll
        for (int d = 2; d >= 1; d >>= 1) {
            ss += __shfl_xor_sync(0xffffffff, ss, d);
            uu += __shfl_xor_sync(0xffffffff, uu, d);
        }
        if ((lane & 3) == 0) {
            const int row = warp * 16 + i * 8 + (lane >> 2);
            const int t = mb * TileM + row;
            p[row * PStride + 24] = ss;
            if (!TailRows || t < tokens) p_usq[int64_t(t) * S + split] = uu;
        }
    }

    const uint64_t phase_target = phase_barrier_arrive_u64<S>(a.counters, tid, mb);

    constexpr int NormCTAs = (S >= 80) ? 64 : 32;
    constexpr int MixWarpsPerTok = (S >= 64 && S < 80) ? 2 : 1;
    constexpr int MixToksPerCta = Warps / MixWarpsPerTok;
    constexpr int MixCTAs = TileM / MixToksPerCta;
    static_assert(NormCTAs + MixCTAs <= S, "Not enough splits for 1-shot epilogue");
    if (split >= NormCTAs + MixCTAs) return;

    if (split < NormCTAs) {
        if constexpr (NormCTAs == 64) {
            const int t = mb * TileM + split;
            if constexpr (TailRows) {
                if (t >= tokens) return;
            }
            constexpr int Packs = H / (Threads * 8); // 5
            struct __align__(1024) NormStorage1 {
                __ppu_bfloat16 weight[H];                 // 10,240 B
                uint4 buf[Packs][Threads];                // 10,240 B
                float warp_sum[Warps];
                uint32_t warp_amax[Warps];
                uint32_t fp4_sf[H / 128];                 //    160 B
            };
            static_assert(sizeof(NormStorage1) <= sizeof(HighMStorage), "NormStorage1 overflow");
            auto& st = *reinterpret_cast<NormStorage1*>(&storage);

            #pragma unroll
            for (int pos = tid * 8; pos < H; pos += Threads * 8)
                primitives::cp_async_16(st.weight + pos, a.weight + pos, true);
            cute::cp_async_fence();

            phase_barrier_wait_u64(a.counters, tid, mb, phase_target);

            auto* y_row = a.y + int64_t(t) * H;
            #pragma unroll
            for (int pack = 0; pack < Packs; ++pack)
                primitives::cp_async_16(&st.buf[pack][tid], y_row + pack * (Threads * 8) + tid * 8, true);
            cute::cp_async_fence();

            const volatile float* usq_ptr = a.partials + tokens_pad * S * PStride + int64_t(t) * S;
            float usq_local = 0.f;
            #pragma unroll
            for (int s = tid; s < S; s += Threads)
                usq_local += usq_ptr[s];
            #pragma unroll
            for (int shift = 16; shift >= 1; shift >>= 1)
                usq_local += __shfl_xor_sync(0xffffffff, usq_local, shift);
            if (lane == 0) st.warp_sum[warp] = usq_local;
            cute::cp_async_wait<0>();
            __syncthreads();

            float inverse = rsqrtf(fmaf(st.warp_sum[0] + st.warp_sum[1] + st.warp_sum[2] + st.warp_sum[3],
                                        1.f / float(H), a.norm_eps));
            asm volatile("" : "+f"(inverse));
            uint32_t token_amax = 0;
            uint32_t sf_reg = 0;
            const int lane_pair = lane >> 1;
            const int sf_src_lane = (lane & 1) << 4;
            uint4 norm_out[PerTokenFP8 ? Packs : 1];
            const float norm_scale = a.norm_scale;

            #pragma unroll
            for (int pack = 0; pack < Packs; ++pack) {
                const int h = pack * (Threads * 8) + tid * 8;
                const uint4 u_vec = st.buf[pack][tid];
                const uint4 w_vec = *reinterpret_cast<const uint4*>(st.weight + h);
                const auto* uv = reinterpret_cast<const __ppu_bfloat162*>(&u_vec);
                const auto* wv = reinterpret_cast<const __ppu_bfloat162*>(&w_vec);
                uint4 output;
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const float2 u = DG_BF1622FLOAT2(uv[z]);
                    const float2 w = DG_BF1622FLOAT2(wv[z]);
                    reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                        DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                              __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
                }
                if constexpr (PerTokenFP8) {
                    const uint32_t local_amax = bf16x8_amax_u16(output);
                    if constexpr (StoreFP4) {
                        uint32_t fp4_word, sf_word;
                        quantize_mxfp4_word(output, local_amax, fp4_word, sf_word);
                        if constexpr (StoreBF16) {
                            tix::st_global_wt_v4(y_row + h, output);
                        }
                        *reinterpret_cast<uint32_t*>(a.y_fp4 + int64_t(t) * (H / 2) + (h >> 1)) = fp4_word;
                        const uint32_t sf_src = __shfl_sync(0xffffffff, sf_word, sf_src_lane);
                        sf_reg = (lane_pair == pack) ? sf_src : sf_reg;
                    } else {
                        if constexpr (StoreBF16) {
                            tix::st_global_wt_v4(y_row + h, output);
                        }
                    }
                    token_amax = max(token_amax, local_amax);
                    norm_out[pack] = output;
                } else if constexpr (StoreBF16 && !StoreFP8 && !StoreFP4) {
                    tix::st_global_wt_v4(y_row + h, output);
                } else if constexpr (!StoreFP8 && StoreFP4) {
                    uint32_t fp4_word, sf_word;
                    quantize_mxfp4_word(output, bf16x8_amax_u16(output), fp4_word, sf_word);
                    if constexpr (StoreBF16) {
                        tix::st_global_wt_v4(y_row + h, output);
                    }
                    *reinterpret_cast<uint32_t*>(a.y_fp4 + int64_t(t) * (H / 2) + (h >> 1)) = fp4_word;
                    const uint32_t sf_src = __shfl_sync(0xffffffff, sf_word, sf_src_lane);
                    sf_reg = (lane_pair == pack) ? sf_src : sf_reg;
                } else {
                    token_amax = max(token_amax, store_norm<H, StoreBF16, StoreFP8, SFBlockM, 1, PerTokenFP8, false, StoreFP4>(
                        a, &output, t, h, y_row + h, true));
                }
            }

            if constexpr (StoreFP4 && !PerTokenFP8 && !StoreFP8) {
                if (lane < 10) st.fp4_sf[(lane >> 1) * 8 + warp * 2 + (lane & 1)] = sf_reg;
                __syncthreads();
                if (tid < 40) a.y_fp4_sf[int64_t(t) * (H / 128) + tid] = st.fp4_sf[tid];
            }
            if constexpr (PerTokenFP8) {
                if constexpr (StoreFP4) {
                    if (lane < 10) st.fp4_sf[(lane >> 1) * 8 + warp * 2 + (lane & 1)] = sf_reg;
                }
                #pragma unroll
                for (int shift = 1; shift < 32; shift <<= 1)
                    token_amax = max(token_amax, __shfl_xor_sync(0xffffffff, token_amax, shift));
                if (lane == 0) st.warp_amax[warp] = token_amax;
                __syncthreads();
                if constexpr (StoreFP4) {
                    if (tid < 40) a.y_fp4_sf[int64_t(t) * (H / 128) + tid] = st.fp4_sf[tid];
                }
                token_amax = max(max(st.warp_amax[0], st.warp_amax[1]), max(st.warp_amax[2], st.warp_amax[3]));
                float scale, fp8_inv;
                compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(token_amax)), scale, fp8_inv);
                if (tid == 0)
                    reinterpret_cast<float*>(a.primary_sf)[int64_t(t) * a.sf_stride_token] = scale;
                uint8_t* dst = a.y_fp8 + int64_t(t) * H + tid * 8;
                #pragma unroll
                for (int pack = 0; pack < Packs; ++pack) {
                    const uint4 in = norm_out[pack];
                    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&in);
                    uint2 packed;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float2 lo = DG_BF1622FLOAT2(pairs[i * 2]);
                        const float2 hi = DG_BF1622FLOAT2(pairs[i * 2 + 1]);
                        reinterpret_cast<uint32_t*>(&packed)[i] = __hg_fp8x4_e4m3(
                            make_float4(lo.x * fp8_inv, lo.y * fp8_inv, hi.x * fp8_inv, hi.y * fp8_inv)).__x;
                    }
                    tix::st_global_wt_v2(dst + pack * (Threads * 8), packed);
                }
            }
            return;
        }
        if constexpr (TailRows) {
            if (mb * TileM + split * 2 >= tokens) return;
        }
        constexpr int RingSlots = 4;
        constexpr int SlotThreads = 64;
        constexpr int Packs = H / (SlotThreads * 8); // 10
        struct __align__(1024) NormStorage {
            __ppu_bfloat16 weight[H];                 // 10,240 B (shared by 2 tokens)
            uint4 buf[2][RingSlots][SlotThreads];     //  8,192 B (4-stage async ring)
            uint16_t fp4_sf[2][H / 32];               //    640 B (MXFP4 biased_exp staging)
            float warp_sum[2][2];
            uint32_t warp_amax[2][2];
        };
        static_assert(sizeof(NormStorage) <= sizeof(HighMStorage), "NormStorage overflow");
        auto& st = *reinterpret_cast<NormStorage*>(&storage);

        const int slot = warp >> 1;
        const int lw = warp & 1;
        const int ltid = lw * 32 + lane;
        const int t = mb * TileM + split * 2 + slot;
        const bool valid = !TailRows || t < tokens;
        const int safe_t = valid ? t : (tokens - 1);

        #pragma unroll
        for (int pos = tid * 8; pos < H; pos += Threads * 8)
            primitives::cp_async_16(st.weight + pos, a.weight + pos, true);
        cute::cp_async_fence();

        phase_barrier_wait_u64(a.counters, tid, mb, phase_target);

        auto* y_row = a.y + int64_t(safe_t) * H;
        #pragma unroll
        for (int pack = 0; pack < RingSlots; ++pack) {
            primitives::cp_async_16(&st.buf[slot][pack][ltid], y_row + pack * (SlotThreads * 8) + ltid * 8, valid);
            cute::cp_async_fence();
        }

        const volatile float* usq_ptr = a.partials + tokens_pad * S * PStride + int64_t(safe_t) * S;
        float usq_local = 0.f;
        if constexpr (S % 4 == 0) {
            #pragma unroll
            for (int s = ltid * 4; s < S; s += SlotThreads * 4) {
                const float4 v4 = *reinterpret_cast<const float4*>(const_cast<const float*>(usq_ptr + s));
                usq_local += (v4.x + v4.y) + (v4.z + v4.w);
            }
        } else if constexpr (S % 2 == 0) {
            #pragma unroll
            for (int s = ltid * 2; s < S; s += SlotThreads * 2) {
                const float2 v2 = *reinterpret_cast<const float2*>(const_cast<const float*>(usq_ptr + s));
                usq_local += v2.x + v2.y;
            }
        } else {
            #pragma unroll
            for (int s = ltid; s < S; s += SlotThreads)
                usq_local += usq_ptr[s];
        }
        #pragma unroll
        for (int shift = 16; shift >= 1; shift >>= 1)
            usq_local += __shfl_xor_sync(0xffffffff, usq_local, shift);
        if (lane == 0) st.warp_sum[slot][lw] = usq_local;
        cute::cp_async_wait<3>();
        __syncthreads();

        float inverse = rsqrtf(fmaf(st.warp_sum[slot][0] + st.warp_sum[slot][1], 1.f / float(H), a.norm_eps));
        asm volatile("" : "+f"(inverse));
        uint32_t token_amax = 0;
        __ppu_bfloat16 token_amax_bf16 = DG_USHORT_AS_BF16(0);
        uint4 norm_out[PerTokenFP8 ? Packs : 1];
        uint32_t bexp_reg[(PerTokenFP8 && StoreFP4) ? Packs : 1];
        const float norm_scale = a.norm_scale;
        uint16_t* sf_ptr = &st.fp4_sf[slot][ltid >> 2];

        #pragma unroll
        for (int pack = 0; pack < Packs; ++pack) {
            if (pack > 0) {
                if (pack <= Packs - RingSlots) cute::cp_async_wait<3>();
                else if (pack == Packs - 3) cute::cp_async_wait<2>();
                else if (pack == Packs - 2) cute::cp_async_wait<1>();
                else cute::cp_async_wait<0>();
            }
            const int h = pack * (SlotThreads * 8) + ltid * 8;
            const uint4 u_vec = st.buf[slot][pack & 3][ltid];
            if (pack + RingSlots < Packs) {
                primitives::cp_async_16(&st.buf[slot][pack & 3][ltid],
                    y_row + (pack + RingSlots) * (SlotThreads * 8) + ltid * 8, valid);
                cute::cp_async_fence();
            }
            const uint4 w_vec = *reinterpret_cast<const uint4*>(st.weight + h);
            const auto* uv = reinterpret_cast<const __ppu_bfloat162*>(&u_vec);
            const auto* wv = reinterpret_cast<const __ppu_bfloat162*>(&w_vec);
            uint4 output;
            auto* ov = reinterpret_cast<__ppu_bfloat162*>(&output);
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                const float2 u = DG_BF1622FLOAT2(uv[z]);
                const float2 w = DG_BF1622FLOAT2(wv[z]);
                ov[z] = DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                              __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
            }
            if constexpr (PerTokenFP8) {
                if constexpr (StoreBF16) {
                    if (valid) {
                        tix::st_global_wt_v4(y_row + h, output);
                    }
                }
                if constexpr (StoreFP4) {
                    const __ppu_bfloat16 local_amax = bf16x8_amax_bf16(output);
                    token_amax_bf16 = __hmax(token_amax_bf16, local_amax);
                    const uint32_t biased_exp = mxfp4_biased_exp_from_amax(local_amax);
                    bexp_reg[pack] = biased_exp;
                    if ((lane & 3) == 0) {
                        sf_ptr[pack * 16] = static_cast<uint16_t>(biased_exp);
                    }
                } else {
                    const uint32_t local_amax = bf16x8_amax_u16(output);
                    token_amax = max(token_amax, local_amax);
                }
                norm_out[pack] = output;
            } else if constexpr (StoreBF16 && !StoreFP8 && !StoreFP4) {
                if (valid) {
                    tix::st_global_wt_v4(y_row + h, output);
                }
            } else if constexpr (!StoreFP8 && StoreFP4) {
                if constexpr (StoreBF16) {
                    if (valid) {
                        tix::st_global_wt_v4(y_row + h, output);
                    }
                }
                const uint32_t biased_exp = mxfp4_biased_exp_from_amax(bf16x8_amax_bf16(output));
                if ((lane & 3) == 0) {
                    sf_ptr[pack * 16] = static_cast<uint16_t>(biased_exp);
                }
                const __ppu_bfloat162 scale_bf16x2 =
                    DG_BF162BF162(DG_USHORT_AS_BF16(static_cast<uint16_t>((254u - biased_exp) << 7)));
                const float2 f0 = DG_BF1622FLOAT2(__hmul2(ov[0], scale_bf16x2));
                const float2 f1 = DG_BF1622FLOAT2(__hmul2(ov[1], scale_bf16x2));
                const float2 f2 = DG_BF1622FLOAT2(__hmul2(ov[2], scale_bf16x2));
                const float2 f3 = DG_BF1622FLOAT2(__hmul2(ov[3], scale_bf16x2));
                const uint32_t fp4_word = tix::cvt_rte_fp4x8_f32_packed(
                    f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y);
                if (valid) {
                    *reinterpret_cast<uint32_t*>(a.y_fp4 + int64_t(safe_t) * (H / 2) + (h >> 1)) = fp4_word;
                }
            } else {
                token_amax = max(token_amax, store_norm<H, StoreBF16, StoreFP8, SFBlockM, 1, PerTokenFP8, false, StoreFP4>(
                    a, &output, safe_t, h, y_row + h, valid));
            }
        }

        if constexpr (StoreFP4 && !PerTokenFP8 && !StoreFP8) {
            __syncthreads();
            if (valid && ltid < 40) {
                const uint2 e = *reinterpret_cast<const uint2*>(st.fp4_sf[slot] + ltid * 4);
                tix::st_global_cs_u32(a.y_fp4_sf + int64_t(t) * (H / 128) + ltid, __byte_perm(e.x, e.y, 0x6420));
            }
        }
        if constexpr (PerTokenFP8) {
            if constexpr (StoreFP4) {
                #pragma unroll
                for (int shift = 1; shift < 32; shift <<= 1)
                    token_amax_bf16 = __hmax(token_amax_bf16, bf16_shfl_xor(token_amax_bf16, shift));
                if (lane == 0) st.warp_amax[slot][lw] = static_cast<uint32_t>(DG_BF16_AS_USHORT(token_amax_bf16));
            } else {
                #pragma unroll
                for (int shift = 1; shift < 32; shift <<= 1)
                    token_amax = max(token_amax, __shfl_xor_sync(0xffffffff, token_amax, shift));
                if (lane == 0) st.warp_amax[slot][lw] = token_amax;
            }
            __syncthreads();
            if (valid) {
                if constexpr (StoreFP4) {
                    if (ltid < 40) {
                        const uint2 e = *reinterpret_cast<const uint2*>(st.fp4_sf[slot] + ltid * 4);
                        tix::st_global_cs_u32(a.y_fp4_sf + int64_t(t) * (H / 128) + ltid, __byte_perm(e.x, e.y, 0x6420));
                    }
                }
                token_amax = max(st.warp_amax[slot][0], st.warp_amax[slot][1]);
                float scale, fp8_inv;
                compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(token_amax)), scale, fp8_inv);
                if (ltid == 0)
                    reinterpret_cast<float*>(a.primary_sf)[int64_t(t) * a.sf_stride_token] = scale;
                uint8_t* dst = a.y_fp8 + int64_t(t) * H + ltid * 8;
                uint8_t* fp4_dst = StoreFP4 ? (a.y_fp4 + int64_t(t) * (H / 2) + ltid * 4) : nullptr;
                #pragma unroll
                for (int pack = 0; pack < Packs; ++pack) {
                    const uint32_t biased_exp = StoreFP4 ? bexp_reg[pack] : 0u;
                    const uint4 in = norm_out[pack];
                    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&in);
                    const float2 f0 = DG_BF1622FLOAT2(pairs[0]);
                    const float2 f1 = DG_BF1622FLOAT2(pairs[1]);
                    const float2 f2 = DG_BF1622FLOAT2(pairs[2]);
                    const float2 f3 = DG_BF1622FLOAT2(pairs[3]);
                    uint2 packed;
                    packed.x = __hg_fp8x4_e4m3(make_float4(f0.x * fp8_inv, f0.y * fp8_inv, f1.x * fp8_inv, f1.y * fp8_inv)).__x;
                    packed.y = __hg_fp8x4_e4m3(make_float4(f2.x * fp8_inv, f2.y * fp8_inv, f3.x * fp8_inv, f3.y * fp8_inv)).__x;
                    tix::st_global_wt_v2(dst + pack * (SlotThreads * 8), packed);
                    if constexpr (StoreFP4) {
                        const float scale_f32 = __uint_as_float((254u - biased_exp) << 23);
                        const uint32_t fp4_word = tix::cvt_rte_fp4x8_f32_packed(
                            f0.x * scale_f32, f0.y * scale_f32, f1.x * scale_f32, f1.y * scale_f32,
                            f2.x * scale_f32, f2.y * scale_f32, f3.x * scale_f32, f3.y * scale_f32);
                        tix::st_global_wt_u32(fp4_dst + pack * (SlotThreads * 4), fp4_word);
                    }
                }
            }
        }
    } else {
        const int mix_id = split - NormCTAs;
        if constexpr (TailRows) {
            if (mb * TileM + mix_id * MixToksPerCta >= tokens) return;
        }
        phase_barrier_wait_u64(a.counters, tid, mb, phase_target);
        constexpr int Chunk = LowSplitOpt ? 8 : 16;
        if constexpr (MixWarpsPerTok == 1) {
            const int row = mix_id * Warps + warp;
            const int t = mb * TileM + row;
            if constexpr (TailRows) if (t >= tokens) return;
            const volatile float* pt = a.partials + (int64_t(mb) * S * TileM + row) * PStride;
            float v = 0.f;
            float cur[Chunk];
            #pragma unroll
            for (int j = 0; j < Chunk; ++j)
                if (lane < 25 && j < S) cur[j] = pt[j * TileM * PStride + lane];
            #pragma unroll
            for (int base = 0; base < S; base += Chunk) {
                float nxt[Chunk];
                if (base + Chunk < S) {
                    #pragma unroll
                    for (int j = 0; j < Chunk; ++j)
                        if (lane < 25 && base + Chunk + j < S) nxt[j] = pt[(base + Chunk + j) * TileM * PStride + lane];
                }
                #pragma unroll
                for (int j = 0; j < Chunk; ++j)
                    if (lane < 25 && base + j < S) v += cur[j];
                if (base + Chunk < S) {
                    #pragma unroll
                    for (int j = 0; j < Chunk; ++j) cur[j] = nxt[j];
                }
            }
            const float sq_val = __shfl_sync(0xffffffff, v, 24);
            const float scale = rsqrtf(fmaf(sq_val, 1.f / float(4 * H), a.hc_eps));
            float c = fmaf(__shfl_sync(0xffffffff, v, lane < 16 ? lane + 8 : 0) * scale,
                           a.scales[2], a.bases[lane < 16 ? lane + 8 : 0]);
            if (lane < 8) {
                const float val = fmaf(v * scale, a.scales[lane >= 4], a.bases[lane]);
                const float sig = __ppu_sgmdf(val);
                if (lane < 4) a.new_pre[t * 4 + lane] = sig + a.pre_eps;
                else a.new_post[t * 4 + lane - 4] = sig * a.post_scale;
            }
            float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            c = expf(c - mx);
            float sum = c + __shfl_xor_sync(0xffffffff, c, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            c = fmaf(c, __ppu_rcpf(sum), a.sink_eps);
            sum = c + __shfl_xor_sync(0xffffffff, c, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
            c = c * __ppu_rcpf(sum + a.sink_eps);
            #pragma unroll
            for (int iter = 1; iter < Iters; ++iter) {
                sum = c + __shfl_xor_sync(0xffffffff, c, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                c = c * __ppu_rcpf(sum + a.sink_eps);
                sum = c + __shfl_xor_sync(0xffffffff, c, 4);
                sum += __shfl_xor_sync(0xffffffff, sum, 8);
                c = c * __ppu_rcpf(sum + a.sink_eps);
            }
            if (lane < 16) a.new_comb[t * 16 + lane] = c;
        } else {
            auto* w1_sum = reinterpret_cast<float (*)[32]>(&storage);
            const int slot = warp >> 1;
            const int sub = warp & 1;
            const int row = mix_id * MixToksPerCta + slot;
            const int t = mb * TileM + row;
            const bool valid = !TailRows || t < tokens;
            const int safe_row = valid ? row : 0;
            constexpr int HalfS = S / 2;
            const int my_n = sub ? (S - HalfS) : HalfS;
            const volatile float* pt = a.partials + (int64_t(mb) * S * TileM + (sub ? HalfS : 0) * TileM + safe_row) * PStride;
            float v = 0.f;
            float cur[Chunk];
            #pragma unroll
            for (int j = 0; j < Chunk; ++j)
                if (lane < 25 && j < my_n) cur[j] = pt[j * TileM * PStride + lane];
            #pragma unroll
            for (int base = 0; base < my_n; base += Chunk) {
                float nxt[Chunk];
                if (base + Chunk < my_n) {
                    #pragma unroll
                    for (int j = 0; j < Chunk; ++j)
                        if (lane < 25 && base + Chunk + j < my_n) nxt[j] = pt[(base + Chunk + j) * TileM * PStride + lane];
                }
                #pragma unroll
                for (int j = 0; j < Chunk; ++j)
                    if (lane < 25 && base + j < my_n) v += cur[j];
                if (base + Chunk < my_n) {
                    #pragma unroll
                    for (int j = 0; j < Chunk; ++j) cur[j] = nxt[j];
                }
            }
            if (sub == 1 && lane < 25) w1_sum[slot][lane] = v;
            __syncthreads();
            if (sub == 1 || !valid) return;
            if (lane < 25) v += w1_sum[slot][lane];
            const float sq_val = __shfl_sync(0xffffffff, v, 24);
            const float scale = rsqrtf(fmaf(sq_val, 1.f / float(4 * H), a.hc_eps));
            float c = fmaf(__shfl_sync(0xffffffff, v, lane < 16 ? lane + 8 : 0) * scale,
                           a.scales[2], a.bases[lane < 16 ? lane + 8 : 0]);
            if (lane < 8) {
                const float val = fmaf(v * scale, a.scales[lane >= 4], a.bases[lane]);
                const float sig = __ppu_sgmdf(val);
                if (lane < 4) a.new_pre[t * 4 + lane] = sig + a.pre_eps;
                else a.new_post[t * 4 + lane - 4] = sig * a.post_scale;
            }
            float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            c = expf(c - mx);
            float sum = c + __shfl_xor_sync(0xffffffff, c, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            c = fmaf(c, __ppu_rcpf(sum), a.sink_eps);
            sum = c + __shfl_xor_sync(0xffffffff, c, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
            c = c * __ppu_rcpf(sum + a.sink_eps);
            #pragma unroll
            for (int iter = 1; iter < Iters; ++iter) {
                sum = c + __shfl_xor_sync(0xffffffff, c, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                c = c * __ppu_rcpf(sum + a.sink_eps);
                sum = c + __shfl_xor_sync(0xffffffff, c, 4);
                sum += __shfl_xor_sync(0xffffffff, sum, 8);
                c = c * __ppu_rcpf(sum + a.sink_eps);
            }
            if (lane < 16) a.new_comb[t * 16 + lane] = c;
        }
    }
#endif
}

template<int H, int S, int Iters, bool FullRows=false, bool SingleKernel=false, bool LocalCompletion=false,
         int SingleTileM=32, int TaskSplits=2, bool TailRows=false, bool TailTokens=false, bool VectorCoefficients=true,
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=false, bool Shifted=true, int StreamChunk=0,
         bool CompactK=false, bool PerGroupBarrier=false, bool FnBf16=false, bool StoreFP4=false>
__device__ __forceinline__ void ppu0015_mega_mhc_device(Args a) {
    static_assert(Shifted ? H==5120 : (H==4096 || H==7168), "Unsupported Mega-mHC hidden size");
    static_assert(!SingleKernel || (S>=4 && S<=(CompactK ? 160 : 80) && S%TaskSplits==0 && (!Shifted || Iters==20) && !FullRows),
                  "Unsupported ring specialization");
    static_assert(TaskSplits==1 || TaskSplits==2, "One or two splits per producer task");
    static_assert(!FnBf16 || !LocalCompletion, "FnBf16 uses persistent completion");
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    using namespace primitives::tc02;
    constexpr bool SmallTile=SingleKernel && SingleTileM==16;
    constexpr int M=SingleKernel ? SingleTileM : 64;
    constexpr int Threads=M*2;
    constexpr bool SmallK=CompactK;
    static_assert(!SmallK || (SingleKernel && LocalCompletion && TaskSplits==1 && !StreamChunk &&
                  ((!Shifted && H==4096 && StoreBF16 && !StoreFP8) || (Shifted && H==5120))));
    constexpr int K=SmallK ? 32 : 64;
    constexpr int Copies=K/32, Packets=K/16, LaneK=K/4;
    constexpr int ASwizzle=SmallK ? 1 : 0;
    constexpr int BCubeStride = SingleKernel ? 24*32 : 32*32;
    constexpr bool QuadWeight = SingleKernel && SmallK && !FnBf16 && Shifted && LocalCompletion && TaskSplits == 1 && !StreamChunk;
    struct __align__(1024) DefaultStorage {
        float weights[2][Copies*BCubeStride];
        __ppu_bfloat16 inputs[SingleKernel ? 4 : 5][M*K];
        union {
            struct { float coeff[SmallK ? 1 : M][24]; int next; };
            __ppu_bfloat16 x_scratch[SmallTile ? 2048 : SingleKernel ? M*K : 1];
        };
    };
    struct __align__(1024) QuadStorage {
        float weights[4][Copies*BCubeStride];
        __ppu_bfloat16 inputs[4][M*K];
    };
    using Storage = std::conditional_t<QuadWeight, QuadStorage, DefaultStorage>;
    static_assert(!SingleKernel || sizeof(Storage)==(QuadWeight ? 20480 : SmallK ? 16384 : SingleTileM==64 ? 53248 : SmallTile ? 24576 : 32768),"Unexpected shared storage size");
    static_assert(!SingleKernel || Shifted || sizeof(Storage)>=(Threads/32)*H*sizeof(__ppu_bfloat16),
                  "Storage must cover the normal epilogue's mixed rows");
    static_assert(SingleKernel || sizeof(Storage)>=(Shifted ? 5 : 4)*H*sizeof(__ppu_bfloat16),
                  "Storage must cover the epilogue input and weight staging area");
    __shared__ __align__(1024) Storage storage;
    auto& weights=storage.weights;
    auto& inputs=storage.inputs;
    int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    const int tokens=a.tokens;
    static_assert(!SingleKernel || (SingleTileM==16 || SingleTileM==32 || SingleTileM==64), "Unsupported tile size");
    const int SingleGroups=LocalCompletion && !StreamChunk ? int(gridDim.x) : (tokens+M-1)/M;
    auto* padding=reinterpret_cast<__ppu_bfloat16*>(a.partials + int64_t((tokens+63)/64)*S*64*P);
    int blocks=(SingleKernel && PerGroupBarrier) || LocalCompletion ? SingleGroups : (tokens+63)/64;
    static_assert(!LocalCompletion || SingleKernel,"Local completion requires the single-kernel path");
    const uint32_t cooperative_task = blockIdx.x * S + blockIdx.y * TaskSplits;
    const int base_ctas=StreamChunk ? SingleGroups*(S-1) : 0;
    const int tail_ctas=StreamChunk ? int(gridDim.x)-base_ctas : 0;
    const bool tail_cta=StreamChunk && int(blockIdx.x)>=base_ctas;
    int stream_group=StreamChunk ? (tail_cta ? int(blockIdx.x)-base_ctas : int(blockIdx.x)%SingleGroups) : 0;
    const int stream_split=StreamChunk ? (tail_cta ? S-1 : int(blockIdx.x)/SingleGroups) : 0;
    int produced=0;
    while(true) {
        using TaskIndex=std::conditional_t<SingleKernel,uint32_t,int>;
        TaskIndex first_task = 0;
        if constexpr(StreamChunk) {
            if(stream_group>=SingleGroups) break;
            first_task=stream_group*S+stream_split;
        } else if constexpr(LocalCompletion) {
            first_task=cooperative_task;
        } else if(!SingleKernel && (S==80 || S==40) && blocks*S<=gridDim.x) {
            first_task=blockIdx.x;
        } else {
            if(tid==0) storage.next=atomicAdd(a.counters+blocks,SingleKernel ? TaskSplits : 1);
            __syncthreads();
            first_task=static_cast<TaskIndex>(storage.next);
            if constexpr(SingleKernel) __syncthreads();
            if(first_task>=(SingleKernel ? SingleGroups : blocks)*S) break;
        }
        float4 resident_coeff[2][6];
        auto load_resident_coeff=[&] {
            if constexpr(SingleKernel) {
                #pragma unroll
                for(int part=0;part<2;++part) {
                    const int t=(first_task/S)*M+warp*16+part*8+lane/4;
                    if constexpr(TailRows) if(t>=tokens) {
                        #pragma unroll
                        for(int j=0;j<6;++j) resident_coeff[part][j]=make_float4(0,0,0,0);
                        continue;
                    }
                    if constexpr(Shifted) resident_coeff[part][0]=*reinterpret_cast<const float4*>(a.pre+t*4);
                    resident_coeff[part][1]=*reinterpret_cast<const float4*>(a.post+t*4);
                    #pragma unroll
                    for(int j=0;j<4;++j)
                        resident_coeff[part][2+j]=*reinterpret_cast<const float4*>(a.comb+t*16+j*4);
                }
            }
        };
        if constexpr(!StreamChunk && !QuadWeight) load_resident_coeff();
        __ppu_bfloat16* residual_row[2];
        __ppu_bfloat16* mixed_row[2];
        if constexpr(SingleKernel && TaskSplits==1) {
            #pragma unroll
            for(int part=0;part<2;++part) {
                const int row_in_group=warp*16+part*8+lane/4;
                const int t=(first_task/S)*M+row_in_group;
                residual_row[part]=a.new_residual+int64_t(t)*(4*H);
                if constexpr(Shifted) mixed_row[part]=a.y+int64_t(t)*H;
                if constexpr(TailRows) if(t>=tokens) {
                    residual_row[part]=padding+(t-tokens)*5*H;
                    if constexpr(Shifted) mixed_row[part]=padding+(t-tokens)*5*H+4*H;
                }
            }
        }
        #pragma unroll 1
        for(int subtask=0;subtask<(SingleKernel ? TaskSplits : 1);++subtask) {
        TaskIndex task=first_task+subtask;
        TaskIndex mb=task/S, split=task%S;
        int begin=(H/K)*split/S, end=(H/K)*(split+1)/S;
        if constexpr(SingleKernel && LocalCompletion && Shifted && SingleTileM==32 && TaskSplits==1) {
            constexpr int total_k = H / K;
            constexpr int q = total_k / S;
            constexpr int r = total_k % S;
            if constexpr (r != 0) {
                if (int(split) < r) { begin = int(split) * (q + 1); end = begin + q + 1; }
                else { begin = r * (q + 1) + (int(split) - r) * q; end = begin + q; }
            }
        }
        if constexpr(StreamChunk) {
            begin=stream_split*StreamChunk;
            end=tail_cta ? H/K : begin+StreamChunk;
        }
        if constexpr(!SingleKernel) if(subtask==0)
        #pragma unroll
        for(int z=tid;z<M*6;z+=Threads) {
            int row=z/6,c=z%6,t=mb*M+row;
            if(!Shifted && c==0) continue;
            const float* source=c==0 ? a.pre+t*4 : c==1 ? a.post+t*4 : a.comb+t*16+(c-2)*4;
            primitives::cp_async_16(&storage.coeff[row][c*4],source,(FullRows || t<tokens));
        }
        constexpr bool UseBf16TcSq = SingleKernel && FnBf16 && Shifted;
        float acc[SingleKernel ? 12 : 16]={}, sq[2]={}, usq[2]={};
        float sq_mat[UseBf16TcSq ? 8 : 1]={};
        cute::AiuDesc desc; desc.dim_h=24; desc.dim_w=4*H; desc.stride_w=4*H;
        auto load_b_pair=[&](float* dest,int k) {
            if constexpr(FnBf16) {
                asm volatile(
                    "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16"
                    "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                    :: "r"((void*)dest), "l"(a.fn_bf16),
                    "r"(4*H), "r"(48), "r"(1), "r"(K), "r"(48), "r"(1),
                    "l"((uint64_t)(4*H*2)), "l"((uint64_t)(48*4*H*2)),
                    "r"(k), "r"(0), "r"(0), "r"(ASwizzle));
            } else {
                asm volatile(
                    "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b32"
                    "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                    :: "r"((void*)dest), "l"(a.fn),
                    "r"(4*H), "r"(24), "r"(Copies), "r"(32), "r"(24), "r"(Copies),
                    "l"((uint64_t)(4*H*4)), "l"((uint64_t)(32*4)),
                    "r"(k), "r"(0), "r"(0), "r"(0));
            }
        };
        auto load_b_quad = [&](float* dest, int k) {
            asm volatile(
                "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b32"
                "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                :: "r"((void*)dest), "l"(a.fn),
                "r"(H), "r"(24), "r"(4), "r"(32), "r"(24), "r"(4),
                "l"((uint64_t)(4 * H * 4)), "l"((uint64_t)(H * 4)),
                "r"(k), "r"(0), "r"(0), "r"(0));
        };
        auto load_inputs_quad = [&](int k) {
            asm volatile(
                "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b16"
                "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                :: "r"((void*)inputs[0]), "l"(a.residual),
                "r"(H), "r"(tokens), "r"(4), "r"(K), "r"(M), "r"(4),
                "l"((uint64_t)(4 * H * 2)), "l"((uint64_t)(H * 2)),
                "r"(k), "r"(mb * M), "r"(0), "r"(ASwizzle));
        };
        auto load_x=[&](int xkb) {
            if constexpr(SingleKernel) {
                if(tid==(SmallTile ? 16 : 32)) {
                    void* x_dst = nullptr;
                    if constexpr (QuadWeight) x_dst = (void*)weights[0];
                    else x_dst = (void*)storage.x_scratch;
                    asm volatile(
                        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b16"
                        "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                        :: "r"(x_dst), "l"(a.x),
                        "r"(H), "r"(tokens), "r"(1), "r"(K), "r"(M), "r"(1),
                        "l"((uint64_t)(H*2)), "l"(uint64_t(H)*2*uint64_t(tokens)),
                        "r"(xkb*K), "r"(mb*M), "r"(0), "r"(ASwizzle));
                }
            }
        };
        for(int kb=begin;kb<end;++kb) {
            cute::AiuDesc dr;dr.dim_h=tokens;dr.dim_w=H;dr.stride_w=4*H;
            cute::AiuDesc dx;dx.dim_h=tokens;dx.dim_w=H;dx.stride_w=H;
            uint4 delayed_u[Copies];
            uint4 x_preload[2][Copies];
            if constexpr (QuadWeight) {
                if (kb == begin) {
                    if (tid == 0) load_inputs_quad(kb * K);
                    load_x(kb);
                    cute::cp_async_fence();
                    load_resident_coeff();
                }
                cute::cp_async_wait<0>();
                __syncthreads();
                const auto* x_smem = reinterpret_cast<const __ppu_bfloat16*>(weights[0]);
                #pragma unroll
                for (int xp = 0; xp < 2; ++xp) {
                    const int row = warp * 16 + xp * 8 + (lane >> 2);
                    const int offset = row * K + ((lane & 3) * LaneK ^ (((row >> 1) & 3) * 8));
                    x_preload[xp][0] = *reinterpret_cast<const uint4*>(x_smem + offset);
                }
                __syncthreads();
                // x_scratch (in weights[0]) is consumed; load all 4 routes of a.fn via cube_n=4 AIU during Mix.
                if (tid == 32) load_b_quad(weights[0], kb * K);
                if (warp == 1) cute::cp_async_fence();
            } else {
            if constexpr(!SingleKernel && (S==5 || S==6)) {
                if(kb==begin) {
                    if(tid==0) {
                        AiuLoadA::copy(inputs[0],a.residual,dr,kb*K,mb*M);
                        AiuLoadA::copy(inputs[4],a.x,dx,kb*K,mb*M);
                    }
                    if(tid==32) {
                        AiuLoadA::copy(inputs[1],a.residual+H,dr,kb*K,mb*M);
                        AiuLoadB::copy(weights[0],a.fn,desc,kb*K,0);
                    }
                    if(tid==64) {
                        AiuLoadA::copy(inputs[2],a.residual+2*H,dr,kb*K,mb*M);
                        AiuLoadB::copy(weights[0]+BCubeStride,a.fn,desc,kb*K+32,0);
                    }
                    if(tid==96) AiuLoadA::copy(inputs[3],a.residual+3*H,dr,kb*K,mb*M);
                }
            } else {
                if(tid==0 && kb==begin && (!SingleKernel || subtask==0)) {
                    if constexpr(SingleKernel) {
                        asm volatile(
                            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b16"
                            "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                            :: "r"((void*)inputs[0]), "l"(a.residual),
                            "r"(H), "r"(tokens), "r"(4), "r"(K), "r"(M), "r"(4),
                            "l"((uint64_t)(4*H*2)), "l"((uint64_t)(H*2)),
                            "r"(kb*K), "r"(mb*M), "r"(0), "r"(ASwizzle));
                    } else {
                        #pragma unroll
                        for(int j=0;j<4;++j) AiuLoadA::copy(inputs[j],a.residual+j*H,dr,kb*K,mb*M);
                    }
                    if constexpr(!SingleKernel) AiuLoadA::copy(inputs[4],a.x,dx,kb*K,mb*M);
                    if constexpr(SingleKernel) load_b_pair(weights[0],kb*K);
                    else {
                    AiuLoadB::copy(weights[0],a.fn,desc,kb*K,0);
                    AiuLoadB::copy(weights[0]+BCubeStride,a.fn,desc,kb*K+32,0);
                    }
                }
            }
            if constexpr(SingleKernel) if(kb==begin && subtask==0) {
                load_x(kb);
                if constexpr(SmallK && !FnBf16) {
                    if(tid==32) load_b_pair(weights[1],H+kb*K);
                }
            }
            cute::cp_async_fence();
            if constexpr(StreamChunk)
                if(kb==begin && subtask==0) load_resident_coeff();
            cute::cp_async_wait<0>();__syncthreads();
            if constexpr(SingleKernel)
            #pragma unroll
            for(int xp=0;xp<2;++xp) {
                const int row=warp*16+xp*8+lane/4;
                const int offset=row*K+((lane%4)*LaneK^((SmallK ? ((row>>1)&3) : (row&7))*8));
                #pragma unroll
                for(int xh=0;xh<Copies;++xh)
                    x_preload[xp][xh]=*reinterpret_cast<const uint4*>(storage.x_scratch+(offset^(xh*8)));
            }
            }

            // The tile-start barrier retires route3 reads before staging route1.
            if constexpr(!SingleKernel && S==5) {
                if(tid==0) AiuLoadB::copy(weights[1],a.fn,desc,H+kb*K,0);
                if(tid==32) AiuLoadB::copy(weights[1]+BCubeStride,a.fn,desc,H+kb*K+32,0);
                cute::cp_async_fence();
            }
            #pragma unroll
            for(int part=0;part<2;++part) {
                if constexpr(S==80 || S==40 || S==8 || S==12 || S==6 || S==16 || SingleKernel) {
                    if constexpr(SingleKernel) {
                        int row=warp*16+part*8+lane/4, k=(lane%4)*LaneK;
                        int t=mb*M+row, offset=row*K+(k^((SmallK ? ((row>>1)&3) : (row&7))*8));
                        float4 coeff_vec[5];
                        #pragma unroll
                        for(int j=0;j<5;++j)
                            coeff_vec[j]=resident_coeff[part][j+1];
                        const float4 pre_vector = Shifted ? resident_coeff[part][0] : make_float4(0,0,0,0);
                        const float* local_coeff=reinterpret_cast<const float*>(coeff_vec);
                        __ppu_bfloat16* residual_out=a.new_residual+(int64_t(t)*(4*H)+kb*K+k);
                        if constexpr(TaskSplits==1) residual_out=residual_row[part]+kb*K+k;
                        else if constexpr(TailRows) if(t>=tokens)
                            residual_out=padding+(t-tokens)*5*H+kb*K+k;
                        uint4 packed_r[4][Copies];
                        uint4 old_preload[4][Copies];
                        #pragma unroll
                        for(int half=0;half<Copies;++half)
                            #pragma unroll
                            for(int j=0;j<4;++j)
                                old_preload[j][half]=*reinterpret_cast<const uint4*>(inputs[j]+(offset^(half*8)));
                        asm volatile("" ::: "memory");
                        #pragma unroll 2
                        for(int half=0;half<Copies;++half) {
                            uint4 packed[5];
                            #pragma unroll
                            for(int j=0;j<4;++j)
                                packed[j]=old_preload[j][half];
                            packed[4]=x_preload[part][half];
                            #pragma unroll
                            for(int z=0;z<8;z+=2) {
                            float old[5][2];
                            #pragma unroll
                            for(int j=0;j<5;++j) {
                                const auto* value=reinterpret_cast<const __ppu_bfloat16*>(&packed[j]);
                                old[j][0]=DG_BF162FLOAT(value[z]);
                                old[j][1]=DG_BF162FLOAT(value[z+1]);
                            }
                            #pragma unroll
                            for(int route=0;route<4;++route) {
                                const float post=local_coeff[route];
                                float v0=old[4][0]*post,v1=old[4][1]*post;
                                #pragma unroll
                                for(int j=0;j<4;++j) {
                                    const float comb=local_coeff[4+j*4+route];
                                    v0=fmaf(old[j][0],comb,v0);
                                    v1=fmaf(old[j][1],comb,v1);
                                }
                                const auto rounded=DG_FLOATS2BF162_RN(v0,v1);
                                reinterpret_cast<__ppu_bfloat162*>(&packed_r[route][half])[z/2]=rounded;
                            }
                        }
                        }
                        float u[LaneK]={};
                        #pragma unroll
                        for(int route=0;route<4;++route) {
                            const float pre=reinterpret_cast<const float*>(&pre_vector)[route];
                            #pragma unroll
                            for(int z=0;z<LaneK;z+=2) {
                                const auto rounded=reinterpret_cast<const __ppu_bfloat162*>(packed_r[route])[z/2];
                                const float2 v=DG_BF1622FLOAT2(rounded);
                                if constexpr(!UseBf16TcSq) { sq[part]=fmaf(v.x,v.x,sq[part]); sq[part]=fmaf(v.y,v.y,sq[part]); }
                                if constexpr(Shifted) {u[z]=fmaf(v.x,pre,u[z]);u[z+1]=fmaf(v.y,pre,u[z+1]);}
                            }
                            #pragma unroll
                            for(int half=0;half<Copies;++half) {
                                const uint4 v=packed_r[route][half];
                                if constexpr(FnBf16) {
                                    cutlass::arch::shared_store<16>(
                                        static_cast<uint32_t>(__cvta_generic_to_shared(inputs[route]+(offset^(half*8)))),
                                        &v);
                                } else {
                                    const uint4 matrix_packed=make_uint4(
                                        __byte_perm(v.x,v.z,0x5410), __byte_perm(v.x,v.z,0x7632),
                                        __byte_perm(v.y,v.w,0x5410), __byte_perm(v.y,v.w,0x7632));
                                    if constexpr(!Shifted && StoreBF16 && !StoreFP8 && !LocalCompletion)
                                        *reinterpret_cast<uint4*>(inputs[route]+(offset^(half*8)))=matrix_packed;
                                    else {
                                        cutlass::arch::shared_store<16>(
                                            static_cast<uint32_t>(__cvta_generic_to_shared(inputs[route]+(offset^(half*8)))),
                                            &matrix_packed);
                                    }
                                }
                                if constexpr (QuadWeight) {
                                    tix::st_global_wt_v4(residual_out+route*H+half*8, v);
                                } else if constexpr (FnBf16) {
                                    tix::st_global_cs_v4(residual_out+route*H+half*8, v);
                                } else {
                                    asm volatile("ppu.st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                                        :: "l"(residual_out+route*H+half*8),
                                           "r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w));
                                }
                            }
                        }
                        if constexpr(Shifted) {
                            uint4 packed_u[Copies];
                            #pragma unroll
                            for(int z=0;z<LaneK;z+=2) {
                                auto packed=DG_FLOATS2BF162_RN(u[z],u[z+1]);
                                reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z/2]=packed;
                                if(part!=1) {
                                    float2 v=DG_BF1622FLOAT2(packed);
                                    usq[part]=fmaf(v.x,v.x,usq[part]);usq[part]=fmaf(v.y,v.y,usq[part]);
                                }
                            }
                            #pragma unroll
                            for(int half=0;half<Copies;++half) {
                                if(part==1) delayed_u[half]=packed_u[half];
                                else {
                                    auto* dest=a.y+(int64_t(t)*H+kb*K+k+half*8);
                                    if constexpr(TaskSplits==1) dest=mixed_row[part]+kb*K+k+half*8;
                                    else if constexpr(TailRows) if(t>=tokens)
                                        dest=padding+(t-tokens)*5*H+4*H+kb*K+k+half*8;
                                    *reinterpret_cast<uint4*>(dest)=packed_u[half];
                                }
                            }
                        }
                        if(part==0) {
                            if constexpr (QuadWeight) {
                                // All 4 routes of weights[0..3] are already in flight via load_b_quad.
                            } else if constexpr(SingleKernel && SmallK && !FnBf16) {
                                if(kb>begin || subtask>0) {
                                    if(tid==0) load_b_pair(weights[1],H+kb*K);
                                    cute::cp_async_fence();
                                }
                            } else {
                                if(tid==0) load_b_pair(weights[1],H+kb*K);
                                cute::cp_async_fence();
                            }
                        }
                    } else {
                        int row=warp*16+part*8+lane/4, k=(lane%4)*16;
                        int t=mb*M+row, offset=row*64+(k^((row&7)*8));
                        if(!FullRows && t>=tokens) continue;
                        uint4 packed[5][2];
                        #pragma unroll
                        for(int j=0;j<5;++j) {
                            #pragma unroll
                            for(int half=0;half<2;++half) packed[j][half]=*reinterpret_cast<uint4*>(inputs[j]+(offset^(half*8)));
                        }
                        float4 coeff_vec[6];
                        #pragma unroll
                        for(int j=Shifted?0:1;j<6;++j) coeff_vec[j]=*reinterpret_cast<const float4*>(storage.coeff[row]+j*4);
                        const float* local_coeff=reinterpret_cast<const float*>(coeff_vec);
                        __ppu_bfloat16* residual_out=a.new_residual+(int64_t)t*(4*H)+kb*K+k;
                        uint4 packed_r[4][2];
                        #pragma unroll
                        for(int z=0;z<16;z+=2) {
                            float old[5][2];
                            #pragma unroll
                            for(int j=0;j<5;++j) {
                                const float2 pair=DG_BF1622FLOAT2(reinterpret_cast<const __ppu_bfloat162*>(&packed[j])[z/2]);
                                old[j][0]=pair.x;
                                old[j][1]=pair.y;
                            }
                            #pragma unroll
                            for(int route=0;route<4;++route) {
                                const float post=local_coeff[4+route];
                                float v0=old[4][0]*post,v1=old[4][1]*post;
                                #pragma unroll
                                for(int j=0;j<4;++j) {
                                    const float comb=local_coeff[8+j*4+route];
                                    v0=fmaf(old[j][0],comb,v0);
                                    v1=fmaf(old[j][1],comb,v1);
                                }
                                const auto rounded=DG_FLOATS2BF162_RN(v0,v1);
                                reinterpret_cast<__ppu_bfloat162*>(packed_r[route])[z/2]=rounded;
                            }
                        }
                        float u[LaneK]={};
                        #pragma unroll
                        for(int route=0;route<4;++route) {
                            const float pre=Shifted ? local_coeff[route] : 0.f;
                            #pragma unroll
                            for(int z=0;z<16;z+=2) {
                                const auto rounded=reinterpret_cast<const __ppu_bfloat162*>(packed_r[route])[z/2];
                                const float2 v=DG_BF1622FLOAT2(rounded);
                                sq[part]=fmaf(v.x,v.x,sq[part]);sq[part]=fmaf(v.y,v.y,sq[part]);
                                if constexpr(Shifted) {u[z]=fmaf(v.x,pre,u[z]);u[z+1]=fmaf(v.y,pre,u[z+1]);}
                            }
                            #pragma unroll
                            for(int half=0;half<2;++half) {
                                cutlass::arch::shared_store<16>(
                                    static_cast<uint32_t>(__cvta_generic_to_shared(inputs[route]+(offset^(half*8)))),
                                    &packed_r[route][half]);
                                cutlass::arch::global_store<uint4,16>(packed_r[route][half], residual_out+route*H+half*8, (FullRows || t<tokens));
                            }
                        }
                        if constexpr(Shifted) {
                            uint4 packed_u[Copies];
                            #pragma unroll
                            for(int z=0;z<16;z+=2) {
                                auto packed=DG_FLOATS2BF162_RN(u[z],u[z+1]);
                                reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z/2]=packed;
                                float2 v=DG_BF1622FLOAT2(packed);
                                usq[part]=fmaf(v.x,v.x,usq[part]);usq[part]=fmaf(v.y,v.y,usq[part]);
                            }
                            #pragma unroll
                            for(int half=0;half<2;++half)
                                if((FullRows || t<tokens)) *reinterpret_cast<uint4*>(a.y+(int64_t)t*H+kb*K+k+half*8)=packed_u[half];
                        }
                    }
                } else {
                    int row=warp*16+part*8+lane/4, k=(lane%4)*16;
                    int t=mb*M+row, offset=row*64+(k^((row&7)*8));
                    uint4 packed[5][2];
                    #pragma unroll
                    for(int j=0;j<5;++j) {
                        #pragma unroll
                        for(int half=0;half<2;++half) packed[j][half]=*reinterpret_cast<uint4*>(inputs[j]+(offset^(half*8)));
                    }
                    float old[5][16];
                    #pragma unroll
                    for(int j=0;j<5;++j) {
                        const auto* v=reinterpret_cast<const __ppu_bfloat16*>(&packed[j]);
                        #pragma unroll
                        for(int z=0;z<16;++z) old[j][z]=DG_BF162FLOAT(v[z]);
                    }
                    float4 coeff_vec[6];
                    #pragma unroll
                    for(int j=Shifted?0:1;j<6;++j) coeff_vec[j]=*reinterpret_cast<const float4*>(storage.coeff[row]+j*4);
                    const float* local_coeff=reinterpret_cast<const float*>(coeff_vec);
                    __ppu_bfloat16* residual_out=a.new_residual+(int64_t)t*(4*H)+kb*K+k;
                    float u[16]={};
                    #pragma unroll
                    for(int route=0;route<4;++route) {
                        float post=local_coeff[4+route];
                        float pre=Shifted ? local_coeff[route] : 0.f;
                        float comb[4];
                        #pragma unroll
                        for(int j=0;j<4;++j) comb[j]=local_coeff[8+j*4+route];
                        uint4 packed_r[2];
                        #pragma unroll
                        for(int z=0;z<16;z+=2) {
                            float v0=old[4][z]*post,v1=old[4][z+1]*post;
                            #pragma unroll
                            for(int j=0;j<4;++j) {
                                v0=fmaf(old[j][z],comb[j],v0);
                                v1=fmaf(old[j][z+1],comb[j],v1);
                            }
                            auto packed=DG_FLOATS2BF162_RN(v0,v1);
                            reinterpret_cast<__ppu_bfloat162*>(&packed_r)[z/2]=packed;
                            float2 v=DG_BF1622FLOAT2(packed);
                            sq[part]=fmaf(v.x,v.x,sq[part]);sq[part]=fmaf(v.y,v.y,sq[part]);
                            if constexpr(Shifted) {u[z]=fmaf(v.x,pre,u[z]);u[z+1]=fmaf(v.y,pre,u[z+1]);}
                        }
                        #pragma unroll
                        for(int half=0;half<2;++half) {
                            *reinterpret_cast<uint4*>(inputs[route]+(offset^(half*8)))=packed_r[half];
                            if((FullRows || t<tokens)) *reinterpret_cast<uint4*>(residual_out+route*H+half*8)=packed_r[half];
                        }
                    }
                    if constexpr(Shifted) {
                        uint4 packed_u[2];
                        #pragma unroll
                        for(int z=0;z<16;z+=2) {
                            auto packed=DG_FLOATS2BF162_RN(u[z],u[z+1]);
                            reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z/2]=packed;
                            float2 v=DG_BF1622FLOAT2(packed);
                            usq[part]=fmaf(v.x,v.x,usq[part]);usq[part]=fmaf(v.y,v.y,usq[part]);
                        }
                        #pragma unroll
                        for(int half=0;half<2;++half)
                            if((FullRows || t<tokens)) *reinterpret_cast<uint4*>(a.y+(int64_t)t*H+kb*K+k+half*8)=packed_u[half];
                    }
                }
            }
            if constexpr (QuadWeight) {
                if (warp == 1) cute::cp_async_wait<0>();
                __syncthreads();
            } else {
                __syncwarp();
            }
            if constexpr(SingleKernel && FnBf16) {
                auto smem_u32 = [](const void* ptr) -> uint32_t {
                    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
                };
                const int tile_id = lane >> 3, lr = lane & 7;
                const int a_row = warp * 16 + (tile_id & 1) * 8 + lr;
                const int a_swz = (SmallK ? ((a_row >> 1) & 3) : (a_row & 7)) * 8;
                const int b16_n = (tile_id >> 1) * 8 + lr;
                const int b16_swz = (SmallK ? ((b16_n >> 1) & 3) : (b16_n & 7)) * 8;
                const int b8_n = 16 + lr;
                const int b8_swz = (SmallK ? ((b8_n >> 1) & 3) : (b8_n & 7)) * 8;
                const bool has_next_tile = (kb + 1 < end) || (subtask < TaskSplits - 1);
                uint32_t next_a_bf16[Packets][4];
                #pragma unroll
                for (int route = 0; route < 4; ++route) {
                    const __ppu_bfloat16* sB = reinterpret_cast<const __ppu_bfloat16*>(weights[route & 1]);
                    const __ppu_bfloat16* sB_lo = sB + 24 * K;
                    if (route == 3) {
                        if (warp == 0) {
                            if (has_next_tile) cute::cp_async_wait<1>();
                            else cute::cp_async_wait<0>();
                        }
                        __syncthreads();
                        #pragma unroll
                        for (int ks = 0; ks < Packets; ++ks) {
                            const int b16_col = (ks * 16 + (tile_id & 1) * 8) ^ b16_swz;
                            const int b8_col = (ks * 16 + (tile_id & 1) * 8) ^ b8_swz;
                            uint32_t b0, b1, b2, b3, b4, b5;
                            primitives::ldsm_x4(sB + b16_n * K + b16_col, b0, b1, b2, b3);
                            primitives::ldsm_x2(sB + b8_n * K + b8_col, b4, b5);
                            primitives::mma_bf16_m16n16k16(acc, next_a_bf16[ks][0], next_a_bf16[ks][1], next_a_bf16[ks][2], next_a_bf16[ks][3], b0, b1, b2, b3);
                            primitives::mma_bf16_m16n8k16(acc[8], acc[9], acc[10], acc[11], next_a_bf16[ks][0], next_a_bf16[ks][1], next_a_bf16[ks][2], next_a_bf16[ks][3], b4, b5);
                            if constexpr (UseBf16TcSq) {
                                primitives::mma_bf16_m16n16k16(sq_mat, next_a_bf16[ks][0], next_a_bf16[ks][1], next_a_bf16[ks][2], next_a_bf16[ks][3], next_a_bf16[ks][0], next_a_bf16[ks][2], next_a_bf16[ks][1], next_a_bf16[ks][3]);
                            }
                            primitives::ldsm_x4(sB_lo + b16_n * K + b16_col, b0, b1, b2, b3);
                            primitives::ldsm_x2(sB_lo + b8_n * K + b8_col, b4, b5);
                            primitives::mma_bf16_m16n16k16(acc, next_a_bf16[ks][0], next_a_bf16[ks][1], next_a_bf16[ks][2], next_a_bf16[ks][3], b0, b1, b2, b3);
                            primitives::mma_bf16_m16n8k16(acc[8], acc[9], acc[10], acc[11], next_a_bf16[ks][0], next_a_bf16[ks][1], next_a_bf16[ks][2], next_a_bf16[ks][3], b4, b5);
                        }
                    } else {
                        const __ppu_bfloat16* sA = inputs[route];
                        #pragma unroll
                        for (int ks = 0; ks < Packets; ++ks) {
                            const int a_col = (ks * 16 + (tile_id >> 1) * 8) ^ a_swz;
                            const int b16_col = (ks * 16 + (tile_id & 1) * 8) ^ b16_swz;
                            const int b8_col = (ks * 16 + (tile_id & 1) * 8) ^ b8_swz;
                            uint32_t a0, a1, a2, a3, b0, b1, b2, b3, b4, b5;
                            primitives::ldsm_x4(sA + a_row * K + a_col, a0, a1, a2, a3);
                            primitives::ldsm_x4(sB + b16_n * K + b16_col, b0, b1, b2, b3);
                            primitives::ldsm_x2(sB + b8_n * K + b8_col, b4, b5);
                            primitives::mma_bf16_m16n16k16(acc, a0, a1, a2, a3, b0, b1, b2, b3);
                            primitives::mma_bf16_m16n8k16(acc[8], acc[9], acc[10], acc[11], a0, a1, a2, a3, b4, b5);
                            if constexpr (UseBf16TcSq) {
                                primitives::mma_bf16_m16n16k16(sq_mat, a0, a1, a2, a3, a0, a2, a1, a3);
                            }
                            primitives::ldsm_x4(sB_lo + b16_n * K + b16_col, b0, b1, b2, b3);
                            primitives::ldsm_x2(sB_lo + b8_n * K + b8_col, b4, b5);
                            primitives::mma_bf16_m16n16k16(acc, a0, a1, a2, a3, b0, b1, b2, b3);
                            primitives::mma_bf16_m16n8k16(acc[8], acc[9], acc[10], acc[11], a0, a1, a2, a3, b4, b5);
                        }
                        if (route < 2) {
                            if (warp == 0) cute::cp_async_wait<0>();
                            __syncthreads();
                            if (tid == 0) load_b_pair(weights[route & 1], (route + 2) * H + kb * K);
                            if (has_next_tile && tid == 32) {
                                if (route == 0) load_x(kb + 1);
                                asm volatile(
                                    "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::256B.padz.swzl.b16"
                                    "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                                    :: "r"((void*)inputs[route]), "l"(a.residual + int64_t(route) * H),
                                    "r"(H), "r"(tokens), "r"(1), "r"(K), "r"(M), "r"(1),
                                    "l"((uint64_t)(4 * H * 2)), "l"((uint64_t)(H * 2)),
                                    "r"((kb + 1) * K), "r"(mb * M), "r"(0), "r"(ASwizzle));
                            }
                            cute::cp_async_fence();
                        }
                        if (route == 2) {
                            const __ppu_bfloat16* sA3 = inputs[3];
                            #pragma unroll
                            for (int ks = 0; ks < Packets; ++ks) {
                                const int a_col = (ks * 16 + (tile_id >> 1) * 8) ^ a_swz;
                                primitives::ldsm_x4(sA3 + a_row * K + a_col, next_a_bf16[ks][0], next_a_bf16[ks][1], next_a_bf16[ks][2], next_a_bf16[ks][3]);
                            }
                            if (has_next_tile) {
                                __syncthreads();
                                if (tid == 0) {
                                    asm volatile(
                                        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::256B.padz.swzl.b16"
                                        "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                                        :: "r"((void*)inputs[2]), "l"(a.residual + int64_t(2) * H),
                                        "r"(H), "r"(tokens), "r"(2), "r"(K), "r"(M), "r"(2),
                                        "l"((uint64_t)(4 * H * 2)), "l"((uint64_t)(H * 2)),
                                        "r"((kb + 1) * K), "r"(mb * M), "r"(0), "r"(ASwizzle));
                                }
                                if (tid == 32) load_b_pair(weights[0], (kb + 1) * K);
                                cute::cp_async_fence();
                            }
                            #pragma unroll
                            for (int z = 0; z < LaneK; z += 2) {
                                const auto rounded = reinterpret_cast<const __ppu_bfloat162*>(delayed_u)[z / 2];
                                const float2 v = DG_BF1622FLOAT2(rounded);
                                usq[1] = fmaf(v.x, v.x, usq[1]);
                                usq[1] = fmaf(v.y, v.y, usq[1]);
                            }
                            const int row1 = warp * 16 + 8 + lane / 4, t = mb * M + row1, k = (lane % 4) * LaneK;
                            #pragma unroll
                            for (int half = 0; half < Copies; ++half) {
                                auto* dest = a.y + (int64_t(t) * H + kb * K + k + half * 8);
                                if constexpr (TaskSplits == 1) dest = mixed_row[1] + kb * K + k + half * 8;
                                else if constexpr (TailRows) if (t >= tokens)
                                    dest = padding + (t - tokens) * 5 * H + 4 * H + kb * K + k + half * 8;
                                *reinterpret_cast<uint4*>(dest) = delayed_u[half];
                            }
                        }
                    }
                }
            } else {
            uint32_t next_route_a[SingleKernel ? Packets*4 : 1];
            #pragma unroll (SingleKernel ? 4 : 1)
            for(int route=0;route<4;++route) {
                if(!SingleKernel && route<3 && (S!=5 || route>0)) {
                    if constexpr(S==5 || S==6) {
                        if(tid==0) AiuLoadB::copy(weights[(route+1)%2],a.fn,desc,(route+1)*H+kb*K,0);
                        if(tid==32) AiuLoadB::copy(weights[(route+1)%2]+BCubeStride,a.fn,desc,(route+1)*H+kb*K+32,0);
                    } else {
                        if(tid==0) {
                            AiuLoadB::copy(weights[(route+1)%2],a.fn,desc,(route+1)*H+kb*K,0);
                            AiuLoadB::copy(weights[(route+1)%2]+BCubeStride,a.fn,desc,(route+1)*H+kb*K+32,0);
                        }
                    }
                    cute::cp_async_fence();
                }
                float r[SingleKernel ? Packets*8 : 32];
                auto load_packed_a=[&](int packet) {
                    uint32_t packed[4];
                    cute::PPU0015_TSM_LD_SWZL<float,32,K/2,false,false,1>::copy(
                        packed,inputs[route],packet*8,warp*16);
                    #pragma unroll
                    for(int j=0;j<4;++j) {
                        const int i=packet*8+(j/2)*4+(j&1);
                        r[i]=__uint_as_float(packed[j]<<16);
                        r[i+2]=__uint_as_float(packed[j]&0xffff0000u);
                    }
                };
                if constexpr(SingleKernel) {
                    if(route==3) {
                        #pragma unroll
                        for(int packet=0;packet<Packets;++packet) {
                            #pragma unroll
                            for(int j=0;j<4;++j) {
                                const uint32_t v=next_route_a[packet*4+j];
                                const int i=packet*8+(j/2)*4+(j&1);
                                r[i]=__uint_as_float(v<<16);
                                r[i+2]=__uint_as_float(v&0xffff0000u);
                            }
                        }
                    }
                } else {
                #pragma unroll
                for(int i=0;i<32;++i) {
                    int row=warp*16+(i&1)*8+lane/4;
                    int k=(i/4)*8+((i%4)/2)*4+lane%4;
                    r[i]=DG_BF162FLOAT(inputs[route][row*64+(k^((row&7)*8))]);
                }
                }
                if(route==3 && !SingleKernel) {
                    __syncthreads();
                    if constexpr(S==5 || S==6) {
                        if(kb+1<end) {
                            if(tid==0) {
                                AiuLoadA::copy(inputs[0],a.residual,dr,(kb+1)*K,mb*M);
                                AiuLoadA::copy(inputs[4],a.x,dx,(kb+1)*K,mb*M);
                            }
                            if(tid==32) {
                                AiuLoadA::copy(inputs[1],a.residual+H,dr,(kb+1)*K,mb*M);
                                AiuLoadB::copy(weights[0],a.fn,desc,(kb+1)*K,0);
                            }
                            if(tid==64) {
                                AiuLoadA::copy(inputs[2],a.residual+2*H,dr,(kb+1)*K,mb*M);
                                AiuLoadB::copy(weights[0]+BCubeStride,a.fn,desc,(kb+1)*K+32,0);
                            }
                            if(tid==96) AiuLoadA::copy(inputs[3],a.residual+3*H,dr,(kb+1)*K,mb*M);
                        }
                    } else {
                        if(tid==0 && kb+1<end) {
                            #pragma unroll
                            for(int j=0;j<4;++j) AiuLoadA::copy(inputs[j],a.residual+j*H,dr,(kb+1)*K,mb*M);
                            AiuLoadA::copy(inputs[4],a.x,dx,(kb+1)*K,mb*M);
                            AiuLoadB::copy(weights[0],a.fn,desc,(kb+1)*K,0);
                            AiuLoadB::copy(weights[0]+BCubeStride,a.fn,desc,(kb+1)*K+32,0);
                        }
                    }
                    cute::cp_async_fence();
                }
                if constexpr(S==12 || S==16 || SingleKernel) {
                    if constexpr(SingleKernel) {
                        const bool has_next_tile = (kb+1<end) || (subtask < TaskSplits - 1);
                        if constexpr (!QuadWeight) {
                            if(route==3) {
                                if(warp==0) {
                                    // Wait for B3 while leaving next-tile A in flight.
                                    if(has_next_tile) cute::cp_async_wait<1>();
                                    else cute::cp_async_wait<0>();
                                }
                                __syncthreads();
                            }
                        }
                        uint32_t b_packet[Packets][12];
                        #pragma unroll
                        for(int packet=0;packet<Packets;++packet)
                            manual_lifetime_load_n24<BCubeStride>(b_packet[packet],weights[QuadWeight ? route : (route%2)],packet*2);

                        constexpr bool OverlapB=(!QuadWeight) && ((StreamChunk && S>=9) ||
                            (!LocalCompletion && !Shifted && StoreBF16 && !StoreFP8) ||
                            (LocalCompletion && Shifted && TaskSplits==1));
                        if constexpr (!QuadWeight) {
                            if(route<2) {
                                if constexpr(!OverlapB)
                                    if(warp==0) cute::cp_async_wait<0>();
                                __syncthreads();
                                if(tid==0) load_b_pair(weights[route%2],(route+2)*H+kb*K);
                                if(route==0 && has_next_tile) load_x(kb+1);
                                cute::cp_async_fence();
                            }
                        }
                        if(route<3) {
                            #pragma unroll
                            for(int packet=0;packet<Packets;++packet) load_packed_a(packet);
                        }
                        if(route==2) {
                            #pragma unroll
                            for(int packet=0;packet<Packets;++packet)
                                cute::PPU0015_TSM_LD_SWZL<float,32,K/2,false,false,1>::copy(
                                    next_route_a+packet*4,inputs[3],packet*8,warp*16);
                            if (has_next_tile) {
                                // Both warps must retire current readers before TSM reuse.
                                __syncthreads();
                                if constexpr (QuadWeight) {
                                    if (tid == 0) load_inputs_quad((kb + 1) * K);
                                    load_x(kb + 1); // Overlays dead weights[0], disjoint from weights[3] read in route==3.
                                    cute::cp_async_fence();
                                } else {
                                    if(tid==0) {
                                        asm volatile(
                                            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b16"
                                            "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                                            :: "r"((void*)inputs[0]), "l"(a.residual),
                                            "r"(H), "r"(tokens), "r"(4), "r"(K), "r"(M), "r"(4),
                                            "l"((uint64_t)(4*H*2)), "l"((uint64_t)(H*2)),
                                            "r"((kb+1)*K), "r"(mb*M), "r"(0), "r"(ASwizzle));
                                    }
                                    if(tid==(SmallTile ? 16 : 32))
                                        load_b_pair(weights[0],(kb+1)*K);
                                    cute::cp_async_fence();
                                }
                            }
                        }
                        #pragma unroll
                        for(int packet=0;packet<Packets;++packet)
                            manual_lifetime_drain_n24(acc,reinterpret_cast<const uint32_t*>(r+packet*8),b_packet[packet]);
                        if constexpr(OverlapB) if(route<2) {
                            if(warp==0) cute::cp_async_wait<1>();
                            __syncthreads();
                        }
                        if constexpr (Shifted) if(route==2) {
                            #pragma unroll
                            for(int z=0;z<LaneK;z+=2) {
                                const auto rounded=reinterpret_cast<const __ppu_bfloat162*>(delayed_u)[z/2];
                                const float2 v=DG_BF1622FLOAT2(rounded);
                                usq[1]=fmaf(v.x,v.x,usq[1]);
                                usq[1]=fmaf(v.y,v.y,usq[1]);
                            }
                            const int row1=warp*16+8+lane/4, t=mb*M+row1, k=(lane%4)*LaneK;
                            #pragma unroll
                            for(int half=0;half<Copies;++half) {
                                auto* dest = a.y + (int64_t(t) * H + kb * K + k + half * 8);
                                if constexpr(TaskSplits==1) dest=mixed_row[1]+kb*K+k+half*8;
                                else if constexpr(TailRows) if(t>=tokens)
                                    dest=padding+(t-tokens)*5*H+4*H+kb*K+k+half*8;
                                *reinterpret_cast<uint4*>(dest)=delayed_u[half];
                            }
                        }

                    } else {
                    uint32_t b_packet[2][12];
                    manual_lifetime_load_n24<BCubeStride>(b_packet[0], weights[route%2]);
                    manual_lifetime_advance_n24<BCubeStride>(acc, reinterpret_cast<const uint32_t*>(r),
                                                b_packet[0], b_packet[1], weights[route%2], 2);
                    manual_lifetime_advance_n24<BCubeStride>(acc, reinterpret_cast<const uint32_t*>(r+8),
                                                b_packet[1], b_packet[0], weights[route%2], 4);
                    manual_lifetime_advance_n24<BCubeStride>(acc, reinterpret_cast<const uint32_t*>(r+16),
                                                b_packet[0], b_packet[1], weights[route%2], 6);
                    manual_lifetime_drain_n24(acc, reinterpret_cast<const uint32_t*>(r+24),
                                              b_packet[1]);
                    }
                } else if constexpr(S==80 || S==8) {
                    uint32_t b_packet[2][16];
                    manual_lifetime_load(b_packet[0], weights[route%2]);
                    manual_lifetime_advance(acc, reinterpret_cast<const uint32_t*>(r),
                                            b_packet[0], b_packet[1], weights[route%2], 2);
                    manual_lifetime_advance(acc, reinterpret_cast<const uint32_t*>(r+8),
                                            b_packet[1], b_packet[0], weights[route%2], 4);
                    manual_lifetime_advance(acc, reinterpret_cast<const uint32_t*>(r+16),
                                            b_packet[0], b_packet[1], weights[route%2], 6);
                    manual_lifetime_drain(acc, reinterpret_cast<const uint32_t*>(r+24),
                                          b_packet[1]);
                } else if constexpr(S==5 || S==6) {
                    #pragma unroll
                    for(int ki=0;ki<8;ki+=2) {
                        manual_tf32_pair_n24(acc, reinterpret_cast<const uint32_t*>(r+ki*4),
                                             weights[route%2], ki);
                    }
                } else if constexpr(S==40) {
                    #pragma unroll
                    for(int ki=0;ki<8;ki+=2) {
                        manual_tf32_pair(acc, reinterpret_cast<const uint32_t*>(r+ki*4),
                                         weights[route%2], ki);
                    }
                } else {
                    #pragma unroll
                    for(int ki=0;ki<8;++ki) {
                        float b[8];
                        #pragma unroll
                        for(int g=0;g<2;++g) BTileLoad::copy(b+g*4,weights[route%2],(ki%4)*8,g*16,ki/4,0);
                        #pragma unroll
                        for(int g=0;g<2;++g) {
                            float* d=acc+g*8;
                            const auto* a_frag=reinterpret_cast<const uint32_t*>(r+ki*4);
                            const auto* b_frag=reinterpret_cast<const uint32_t*>(b+g*4);
                            cute::PPU0015_16x16x8_F32TF32TF32F32_TN::fma(
                                d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],
                                a_frag[0],a_frag[1],a_frag[2],a_frag[3],
                                b_frag[0],b_frag[1],b_frag[2],b_frag[3],
                                d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7]);
                        }
                    }
                }
                if(route<3 && !SingleKernel) {
                    cute::cp_async_wait<0>();
                    __syncthreads();
                }
            }
            }
        }
        constexpr bool DecoupledPartials = SingleKernel && Shifted && LocalCompletion && !StreamChunk &&
                                           SingleTileM == 32 && TaskSplits == 1 && S >= 24 && !FnBf16;
        constexpr int PStride = DecoupledPartials ? 25 : P;
        float* p=a.partials+(DecoupledPartials
                ? (int64_t(mb)*S+split)*32*PStride
                : SingleKernel
                ? (int64_t(mb/(64/M))*S*64+split*64+(mb%(64/M))*M)*P
                : (int64_t)task*M*P);
        float* p_usq = DecoupledPartials ? (a.partials + int64_t((tokens + 63) / 64) * 64 * S * PStride) : nullptr;
        constexpr int AccPairs = SingleKernel ? 6 : 8;
        #pragma unroll
        for(int i=0;i<AccPairs;++i) {
            int row=warp*16+(i&1)*8+lane/4;
            int c=(i/2)*8+(lane%4)*2;
            if(c<24) {p[row*PStride+c]=acc[i*2];p[row*PStride+c+1]=acc[i*2+1];}
        }
        if constexpr (UseBf16TcSq) {
            const int grp = lane >> 2;
            if ((lane & 3) == (grp >> 1)) {
                p[(warp * 16 + grp) * PStride + 24]     = (grp & 1) ? sq_mat[1] : sq_mat[0];
                p[(warp * 16 + 8 + grp) * PStride + 24] = (grp & 1) ? sq_mat[7] : sq_mat[6];
            }
            #pragma unroll
            for(int i=0;i<2;++i) {
                float uu=usq[i];
                #pragma unroll
                for(int d=2;d>=1;d/=2) uu+=__shfl_xor_sync(0xffffffff,uu,d);
                if(lane%4==0) {
                    int row=warp*16+i*8+lane/4;
                    p[row*PStride+25]=uu;
                }
            }
        } else {
            #pragma unroll
            for(int i=0;i<2;++i) {
                float ss=sq[i], uu=usq[i];
                #pragma unroll
                for(int d=2;d>=1;d/=2) {
                    ss+=__shfl_xor_sync(0xffffffff,ss,d);
                    uu+=__shfl_xor_sync(0xffffffff,uu,d);
                }
                if(lane%4==0) {
                    int row=warp*16+i*8+lane/4;
                    p[row*PStride+24]=ss;
                    if constexpr (DecoupledPartials) p_usq[int64_t(mb * M + row) * S + split] = uu;
                    else p[row*PStride+25]=uu;
                }
            }
        }
        if constexpr(SingleKernel) ++produced;
        if constexpr(!SingleKernel) {
            cutlass::Barrier::arrive_inc(a.counters,tid,mb,1);
            if constexpr(S!=12) __syncthreads();
        } else {
            if(subtask < TaskSplits - 1) __syncthreads();
        }
        }
        if constexpr(SingleKernel && PerGroupBarrier && !LocalCompletion) {
            cutlass::Barrier::arrive_inc(a.counters,tid,first_task/S,TaskSplits);
        }
        if constexpr(StreamChunk) {
            cutlass::Barrier::arrive_inc(a.counters,tid,stream_group,1);
            if(!tail_cta) break;
            stream_group+=tail_ctas;
            if(stream_group<SingleGroups) __syncthreads();
        } else if constexpr(LocalCompletion) break;
        if(!SingleKernel && (S==80 || S==40) && blocks*S<=gridDim.x) break;
    }
    // Schedule all producers before waiting; arrive_inc releases their stores.
    constexpr bool UsePhaseBarrier = SingleKernel && Shifted && LocalCompletion && !StreamChunk &&
                                     SingleTileM == 32 && TaskSplits == 1 && S >= 24 && !FnBf16;
    if constexpr(StreamChunk) {
        constexpr int rows_per_round=2*(S-1);
        constexpr int main_rows=M-2;
        constexpr bool can_help=main_rows%rows_per_round==0 && main_rows>=3*rows_per_round;
        const bool help=can_help && 2*tail_ctas>=SingleGroups;
        int finish_group=stream_group;
        int begin_row=2*stream_split;
        int end_row=help ? main_rows : M;
        int tail_step=0;
        if constexpr(can_help) {
            if(tail_cta && help) {
                finish_group=int(blockIdx.x)-base_ctas;
                const bool share=finish_group+tail_ctas<SingleGroups;
                if(share) finish_group+=warp*tail_ctas;
                begin_row=main_rows-(share ? warp : 0);
                end_row=M;
                tail_step=share ? 1 : 2;
            }
        }
        if(!tail_cta || help) {
            const int first_row=finish_group%2*M;
            if(can_help && tail_cta)
                cutlass::GenericBarrier<cutlass::detail::SyncwarpSync>::wait_eq(a.counters,lane,finish_group,S);
            else
                cutlass::Barrier::wait_eq(a.counters,tid,finish_group,S);
            finish_normal_bf16<S,Iters,true,false,1,true>(
                a,finish_group/2,reinterpret_cast<__ppu_bfloat16*>(&storage),
                first_row+begin_row,first_row+end_row,tail_step);
        }
    } else if constexpr(SingleKernel) {
        uint64_t phase_target = 0;
        if constexpr (UsePhaseBarrier) {
            phase_target = phase_barrier_arrive_u64<S>(a.counters, tid, cooperative_task / S);
        } else if constexpr(LocalCompletion) {
            cutlass::Barrier::arrive_inc(a.counters,tid,cooperative_task/S,TaskSplits);
        } else if constexpr(!PerGroupBarrier) {
            if(produced) cutlass::Barrier::arrive_inc(a.counters,tid,0,produced);
            else __syncthreads();
        }
        single_ring_finish<H,S,Iters,LocalCompletion,SingleTileM,TailRows,TailTokens,LocalCompletion || VectorCoefficients,
                           StoreBF16,StoreFP8,SFBlockM,PerTokenFP8,Shifted,TaskSplits,CompactK,PerGroupBarrier,UsePhaseBarrier,StoreFP4>(
            a,&storage,cooperative_task,phase_target);
    }
    if constexpr(!SingleKernel) {
        for(int task=blockIdx.x;task<(tokens+3)/4;task+=gridDim.x) {
            int mb=task/16, row=(task%16)*4;
            cutlass::Barrier::wait_eq(a.counters,tid,mb,S);
            finish<H,S,Iters,FullRows,StoreBF16,StoreFP8,SFBlockM,PerTokenFP8,Shifted,4,false,false,StoreFP4>(
                a,mb,reinterpret_cast<__ppu_bfloat16*>(&storage),row,row+4);
            if constexpr(S!=12) __syncthreads();
        }
    }
    if constexpr (!UsePhaseBarrier) {
    // Reset after every CTA reaches exit; later launches must be stream-ordered.
    if constexpr(!SingleKernel) __threadfence();
    __syncthreads();
    if constexpr(SingleKernel && PerGroupBarrier && !LocalCompletion) {
        int& is_last=*reinterpret_cast<int*>(&storage);
        if(tid==0) is_last=(atomicAdd(a.counters+blocks+1,1)==int(gridDim.x)-1);
        __syncthreads();
        if(is_last) {
            const int n_clear=blocks+4;
            for(int i=tid*4;i<(n_clear&~3);i+=Threads*4) {
                asm volatile("ppu.st.global.v4.u32 [%0], {%1,%1,%1,%1};"
                    :: "l"(a.counters+i), "r"(0) : "memory");
            }
            for(int i=(n_clear&~3)+tid;i<n_clear;i+=Threads) {
                asm volatile("ppu.st.global.u32 [%0], %1;"
                    :: "l"(a.counters+i), "r"(0) : "memory");
            }
        }
    } else if(tid==0 && atomicAdd(a.counters+blocks+1,1)==gridDim.x*(LocalCompletion && !StreamChunk ? S/TaskSplits : 1)-1) {
        if constexpr(LocalCompletion) {
            const int n_clear = SingleGroups + 2;
            for(int i=0;i<(n_clear&~3);i+=4) {
                asm volatile("ppu.st.global.v4.u32 [%0], {%1,%1,%1,%1};"
                    :: "l"(a.counters+i), "r"(0) : "memory");
            }
            for(int i=(n_clear&~3);i<n_clear;++i)
                asm volatile("ppu.st.global.u32 [%0], %1;"
                    :: "l"(a.counters+i), "r"(0) : "memory");
        } else {
        if constexpr(SingleKernel) atomicExch(a.counters,0);
        else
            for(int mb=0;mb<blocks;++mb) atomicExch(a.counters+mb,0);
        atomicExch(a.counters+blocks,0);
        atomicExch(a.counters+blocks+1,0);
        }
    }
    }
#endif
}
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
__device__ __forceinline__ void stage2_1ki_asm(
    float (&sq_mat)[8], float (&acc)[8], float (&acc_tail)[8],
    uint32_t a_addr, uint32_t bh_addr, uint32_t bl_addr, uint32_t bt_addr)
{
    uint32_t a0, a1, a2, a3, b0, b1, b2, b3, l0, l1, l2, l3, t0, t1, t2, t3;
    asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr) : "memory");
    asm volatile("ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%8,%9}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(sq_mat[0]), "+f"(sq_mat[1]), "+f"(sq_mat[2]), "+f"(sq_mat[3]), "+f"(sq_mat[4]), "+f"(sq_mat[5]), "+f"(sq_mat[6]), "+f"(sq_mat[7])
        : "r"(a0), "r"(a1) : "memory");
    asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(bh_addr) : "memory");
    asm volatile("ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%8,%9}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(sq_mat[0]), "+f"(sq_mat[1]), "+f"(sq_mat[2]), "+f"(sq_mat[3]), "+f"(sq_mat[4]), "+f"(sq_mat[5]), "+f"(sq_mat[6]), "+f"(sq_mat[7])
        : "r"(a2), "r"(a3) : "memory");
    asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(l0), "=r"(l1), "=r"(l2), "=r"(l3) : "r"(bl_addr) : "memory");
    asm volatile("ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3) : "memory");
    asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3) : "r"(bt_addr) : "memory");
    asm volatile(
        "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, {%20,%21,%22,%23}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, {%24,%25,%26,%27}, {%8,%9,%10,%11,%12,%13,%14,%15};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
          "+f"(acc_tail[0]), "+f"(acc_tail[1]), "+f"(acc_tail[2]), "+f"(acc_tail[3]), "+f"(acc_tail[4]), "+f"(acc_tail[5]), "+f"(acc_tail[6]), "+f"(acc_tail[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(l0), "r"(l1), "r"(l2), "r"(l3), "r"(t0), "r"(t1), "r"(t2), "r"(t3) : "memory");
}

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

template<int H, int S, int Iters, bool TailRows,
         bool StoreBF16, bool StoreFP8, bool PerTokenFP8, bool StoreFP4,
         int SchedMode = 0, bool Fp32Res = false, bool FuseFn = false,
         int NumSMs = 39, bool DieIsolated = true>
__device__ __forceinline__ void ppu0015_mega_mhc_large_tsm_device(Args a) {
    static_assert(H == 5120 && Iters == 20 && (S == 2 || S == 4 || S == 8 || S == 16) && NumSMs >= 16 && NumSMs <= 40,
                  "ppu0015_mega_mhc_large_tsm_device expects H=5120, Iters=20, S in {2,4,8,16}, 16<=NumSMs<=40");
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    using namespace primitives::tc02;
    constexpr int M = 32;
    constexpr int K = 64;
    constexpr int KBlocks = H / K;         // 80
    constexpr int KPerSplit = KBlocks / S; // 40 (S=2), 20 (S=4), 10 (S=8)
    constexpr int ASwizzle = 0;            // 128B swizzle for K=64
    constexpr int P26 = 26;
    constexpr bool IsOneWave = (SchedMode == 2);

    struct __align__(1024) Phase1Smem {
        __ppu_bfloat16 inputs[2][4][M * K];     // 32,768 B (100% double-buffered inputs!)
        __ppu_bfloat16 x_scratch[2][M * K];     //  8,192 B (100% double-buffered x/u!)
        __ppu_bfloat16 weights[4][2 * 24 * K];  // 24,576 B (all 4 routes!)
    }; // 65,536 B EXACT

    struct __align__(1024) Phase2Smem {
        uint4 extra[15][256];                   // 61,440 B (RegVectors=5, 256T)
        uint8_t sf[8][H / 32];                  //  1,280 B (8 warps x 160)
        uint32_t amax[4][2];                    //     32 B (S=8 2-warp/token amax exchange)
    }; // 62,752 B <= 65,536 B

    union __align__(1024) UnionSmem {
        Phase1Smem p1;
        Phase2Smem p2;
    };
    static_assert(sizeof(UnionSmem) == 65536, "UnionSmem must be 64 KiB");
    __shared__ __align__(1024) UnionSmem smem;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tokens = a.tokens;
    const int num_mb = (tokens + M - 1) / M;
    constexpr int StaticNumGroups = (SchedMode == 0) ? (DieIsolated ? 76 : 2 * NumSMs) : (SchedMode == 1) ? NumSMs : 0;
    const int num_groups = (StaticNumGroups > 0) ? StaticNumGroups : num_mb;
    int group_id = 0;
    int split = 0;
    int begin = 0;
    int end = KPerSplit;
    if constexpr (SchedMode == 1) {
        // NumSMs-group S=4 = 4*NumSMs CTAs: L2-coalesced same-split-per-SM (0% SM imbalance).
        const int cta_id = int(blockIdx.x);
        const int linear_by_cu = (cta_id % NumSMs) * 4 + (cta_id / NumSMs);
        split = linear_by_cu / NumSMs;
        group_id = linear_by_cu % NumSMs;
        begin = split * KPerSplit;
        end = begin + KPerSplit;
    } else if constexpr (SchedMode == 2) {
        // Single-wave L2-coalesced bitwise-invariant weighted Split-K (WSK) for num_mb*S <= 4*NumSMs:
        // Heavy SMs (cu < r, q+1 CTAs/SM) receive fewer K-blocks and light SMs (cu >= r, q CTAs/SM) more,
        // with identical [begin, end) boundaries across all groups for 100% bitwise token-invariance.
        const int cta_id = int(blockIdx.x);
        const int total_ctas = num_groups * S;
        const int q = total_ctas / NumSMs;
        const int r = total_ctas - q * NumSMs;
        const int cu = cta_id % NumSMs;
        const int slot = cta_id / NumSMs;
        const int n_heavy = r * (q + 1);
        const int idx = (cu < r)
            ? (cu * (q + 1) + slot)
            : (n_heavy + (cu - r) * q + slot);
        int rem_idx = idx;
        int sp_i = 0;
        #pragma unroll 1
        while (rem_idx >= num_groups) { rem_idx -= num_groups; ++sp_i; }
        group_id = rem_idx;
        split = sp_i;
        if (r == 0 || q == 0 || n_heavy > (S - 1) * num_groups) {
            begin = split * KPerSplit;
            end = begin + KPerSplit;
        } else {
            const int h_fixed = min((n_heavy + num_groups - 1) / num_groups, S - 1);
            const int l_fixed = S - h_fixed;
            const int denom = h_fixed * q + l_fixed * (q + 1);
            auto k_end = [&](int sp) -> int {
                if (sp <= 0) return 0;
                if (sp >= S) return KBlocks;
                const int nh = min(sp, h_fixed);
                const int nl = max(0, sp - h_fixed);
                return ((nh * q + nl * (q + 1)) * KBlocks + denom / 2) / denom;
            };
            begin = k_end(split);
            end   = k_end(split + 1);
        }
    } else if constexpr (!DieIsolated) {
        // Generic 2*NumSMs-group S=2 = 4*NumSMs CTAs: L2-coalesced same-split-per-SM for any CU count.
        const int cta_id = int(blockIdx.x);
        const int linear_by_cu = (cta_id % NumSMs) * 4 + (cta_id / NumSMs);
        split = linear_by_cu / StaticNumGroups;
        group_id = linear_by_cu % StaticNumGroups;
        begin = split * KPerSplit;
        end = begin + KPerSplit;
    } else {
        // Harvested 39-SM dual-die (20+19) die-isolated 76-group S=2 mapping.
        // Synchronize all 4*NumSMs CTAs before any surplus CTA exits so no SM slot
        // can be reused mid-assignment across repeated launches or graph replays.
        unsigned int cuid_u = 0;
        asm volatile("ppu.mov.u32 %0, %%cuid;" : "=r"(cuid_u));
        const int cuid = int(cuid_u);
        const int die = (cuid >= 20) ? 1 : 0;
        const int local_cu = cuid - die * 20;
        int* sm_info = reinterpret_cast<int*>(&smem);
        if (tid == 0) {
            const int slot = atomicAdd(a.counters + 160 + cuid, 1) & 3;
            unsigned int* dmask = reinterpret_cast<unsigned int*>(a.counters + 200);
            if (slot == 0) atomicOr(dmask + die, 1u << local_cu);
            __threadfence();
            constexpr unsigned long long kTotalCtas = static_cast<unsigned long long>(NumSMs * 4);
            auto* arrive_ptr = reinterpret_cast<unsigned long long*>(a.counters) + 101;
            const unsigned long long prev_a = atomicAdd(arrive_ptr, 1ULL);
            const unsigned long long tgt_a = (prev_a / kTotalCtas + 1ULL) * kTotalCtas;
            const volatile unsigned long long* va =
                reinterpret_cast<const volatile unsigned long long*>(arrive_ptr);
            #pragma unroll 1
            while (*va < tgt_a) { __nanosleep(4); }
            volatile unsigned int* vd = reinterpret_cast<volatile unsigned int*>(dmask);
            unsigned int m0 = vd[0], m1 = vd[1];
            #pragma unroll 1
            while (__popc(m0) + __popc(m1) < NumSMs) {
                __nanosleep(4);
                m0 = vd[0]; m1 = vd[1];
            }
            const unsigned int my_m = (die == 0) ? m0 : m1;
            const int cnt_my = __popc(my_m);
            int gid = -1;
            if (cnt_my == 20) {
                if (local_cu < 16) {
                    gid = local_cu * 4 + slot;
                } else if (slot < 3) {
                    gid = 64 + (local_cu - 16) * 3 + slot;
                }
            } else {
                // 19-SM die: find harvested CE (3 SMs), place 4 full CEs in 0..63 and 3-SM CE in 64..75
                const int my_ce = local_cu >> 2;
                int full_before = 0;
                int my_ce_cnt = __popc((my_m >> (my_ce * 4)) & 0xfu);
                if (my_ce_cnt == 4) {
                    for (int ce = 0; ce < my_ce; ++ce) {
                        if (__popc((my_m >> (ce * 4)) & 0xfu) == 4) ++full_before;
                    }
                    gid = (full_before * 4 + (local_cu & 3)) * 4 + slot;
                } else {
                    const unsigned int ce_bits = (my_m >> (my_ce * 4)) & 0xfu;
                    const int pos_in_ce = __popc(ce_bits & ((1u << (local_cu & 3)) - 1u));
                    gid = 64 + pos_in_ce * 4 + slot;
                }
            }
            sm_info[0] = gid;
        }
        __syncthreads();
        group_id = sm_info[0];
        if (group_id < 0) return;
        split = die;
        begin = split * KPerSplit;
        end = begin + KPerSplit;
    }

    if constexpr (FuseFn) {
        // Single-kernel fused division-free per-split fn -> fn_bf16 (hi+lo) + split-0 weight -> weight_scaled (LaneContig).
        // Transitive happens-before: split-0 per-split barrier -> split-0 Phase 1 -> group Phase 1->2 barrier -> Phase 2.
        const int ng_f = (StaticNumGroups > 0) ? StaticNumGroups : num_groups;
        const int k_cnt = (SchedMode == 1) ? KPerSplit : (end - begin);
        const int total_chunks = k_cnt * 96;
        const int g_tid = group_id * 256 + tid;
        const int g_stride = ng_f * 256;
        const int c_off = g_tid & 7;
        const int c_start = g_tid >> 3;
        const int c_stride = ng_f * 32;
        constexpr int RowVec8 = H / 2;
        constexpr int ChVec8 = H / 8;
        const float max_finite_bf16 = __uint_as_float(0x7f7f0000u);
        for (int chunk = c_start; chunk < total_chunks; chunk += c_stride) {
            const int kb_off = chunk / 96;
            const int rc = chunk - kb_off * 96;
            const int row = rc >> 2;
            const int ch = rc & 3;
            const int col8 = ch * ChVec8 + (begin + kb_off) * 8 + c_off;
            const float* src = a.fn + (row * RowVec8 + col8) * 8;
            const float4 fv0 = __ldbl(reinterpret_cast<const float4*>(src));
            const float4 fv1 = __ldbl(reinterpret_cast<const float4*>(src + 4));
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
            const int dst_hi_row = (row < 16) ? row : (row + 16);
            const int dst_lo_row = (row < 16) ? (row + 16) : (row + 24);
            __stbl(reinterpret_cast<uint4*>(a.fn_bf16 + (dst_hi_row * RowVec8 + col8) * 8), hi4);
            __stbl(reinterpret_cast<uint4*>(a.fn_bf16 + (dst_lo_row * RowVec8 + col8) * 8), lo4);
        }
        if (split == 0 && a.weight_scaled != nullptr) {
            for (int wi8 = g_tid; wi8 < H / 8; wi8 += g_stride) {
                const uint4 raw = __ldbl(reinterpret_cast<const uint4*>(a.weight + wi8 * 8));
                const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&raw);
                const float ns = a.norm_scale;
                float sc[8];
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const float2 f2 = DG_BF1622FLOAT2(pairs[z]);
                    sc[z * 2]     = f2.x * ns;
                    sc[z * 2 + 1] = f2.y * ns;
                }
                const int iter = wi8 >> 5;
                const int lane_w = wi8 & 31;
                const int base = iter * 256 + lane_w * 4;
                *reinterpret_cast<float4*>(a.weight_scaled + base) = *reinterpret_cast<const float4*>(sc);
                *reinterpret_cast<float4*>(a.weight_scaled + base + 128) = *reinterpret_cast<const float4*>(sc + 4);
            }
            __threadfence();
        }
        phase_barrier_llc_u64<0>(a.split_counters, tid, 80 + split, true, ng_f);
    }

    __ppu_bfloat16* __restrict__ u_grp =
        reinterpret_cast<__ppu_bfloat16*>(a.partials) + int64_t(group_id) * (M * H);
    float* __restrict__ partials_grp =
        a.partials + int64_t((StaticNumGroups > 0) ? StaticNumGroups : num_groups) * (M * H / 2) + int64_t(group_id) * (S * M * P26);

    using primitives::ld_smem_v4;
    using primitives::st_smem_v4;
    auto smem_u32 = [](const void* ptr) -> uint32_t { return cute::cast_smem_ptr_to_uint(ptr); };
    auto bf2_u32 = [](float a0, float a1) -> uint32_t {
        const __ppu_bfloat162 p = DG_FLOATS2BF162_RN(a0, a1);
        return *reinterpret_cast<const uint32_t*>(&p);
    };

    const int full_waves = IsOneWave ? 1 : (num_mb / ((StaticNumGroups > 0) ? StaticNumGroups : num_groups));
    const int rem_mb = IsOneWave ? 0 : (num_mb - full_waves * ((StaticNumGroups > 0) ? StaticNumGroups : num_groups));
    if constexpr (!IsOneWave) {
        long long step = 0LL;
        if constexpr (SchedMode == 1) {
            step = (full_waves <= 1) ? 0LL
                 : (full_waves == 2) ? 24000LL
                 : (full_waves == 3) ? 34000LL
                                     : 40000LL;
        } else {
            // Wave-scaled 2-phase antiphase stagger:
            // 0 for <=1 wave (zero dead sleep), ramping smoothly through 2..9 waves to full 52K antiphase for >=10 waves.
            step = (num_mb <= num_groups) ? 0LL
                 : (full_waves == 1)      ? 16000LL
                 : (full_waves == 2)      ? 28000LL
                 : (full_waves < 10)      ? 44000LL
                                          : 52000LL;
        }
        const long long dt = static_cast<long long>(group_id & 1) * step;
        if (dt > 0LL) {
            if (tid == 0) { const long long t0 = clock64(); while (clock64() - t0 < dt) { __nanosleep(50); } }
            __syncthreads();
        }
    }

    int prio = 0;
    int L1 = rem_mb;
    int my_waves = 1;
    if constexpr (SchedMode == 0) {
        // General Phase-0-first priority ordering (fast 12-CTA CE P0 first when DieIsolated, then full-CE P0, then P1).
        // Never assigns L2 (+2 tail waves) to staggered Phase-1 groups, eliminating the +40 us Phase-1 straggler across all large M.
        constexpr int HalfGroups = StaticNumGroups / 2;
        const int ce_pos = (DieIsolated && group_id >= 64)
            ? ((group_id - 64) >> 1)
            : ((DieIsolated ? 6 : 0) + (group_id >> 1));
        prio = (group_id & 1) * HalfGroups + ce_pos;
        constexpr int SlowP1Start = DieIsolated ? 44 : HalfGroups;
        constexpr int L2Cap14 = DieIsolated ? 6 : (NumSMs / 6);
        constexpr int L2Cap20 = DieIsolated ? 12 : (NumSMs / 3);
        const int l2_cap = (full_waves >= 20) ? L2Cap20 : ((full_waves >= 14) ? L2Cap14 : 0);
        const int L2 = (rem_mb > SlowP1Start && l2_cap > 0) ? min(rem_mb - SlowP1Start, l2_cap) : 0;
        L1 = rem_mb - L2;
        my_waves = full_waves + (prio < L1 ? 1 : 0) + (prio < L2 ? 1 : 0);
    } else if constexpr (SchedMode == 1) {
        prio = (group_id & 1) * ((NumSMs + 1) / 2) + (group_id >> 1);
        my_waves = full_waves + (prio < L1 ? 1 : 0);
    }

    const int loop_waves = IsOneWave ? 1 : my_waves;
    #pragma unroll 1
    for (int wave_idx = 0; wave_idx < loop_waves; ++wave_idx) {
        int mb;
        if constexpr (IsOneWave) {
            mb = group_id;
        } else if constexpr (SchedMode == 1) {
            mb = (wave_idx < full_waves) ? (wave_idx * NumSMs + group_id) : (full_waves * NumSMs + prio);
        } else {
            if (wave_idx < full_waves) mb = wave_idx * StaticNumGroups + group_id;
            else if (wave_idx == full_waves) mb = full_waves * StaticNumGroups + prio;
            else mb = full_waves * StaticNumGroups + L1 + prio;
        }

        // ==================== PHASE 1 ====================
        {
            const int row_base = mb * M;
            const int rem_rows = TailRows ? min(M, tokens - row_base) : M;
            const auto* res_tile_ptr = a.residual + int64_t(row_base) * (4 * H);
            const auto* x_tile_ptr   = a.x + int64_t(row_base) * H;
            const auto* fn_ptr       = a.fn_bf16;
            auto* new_res_ptr        = a.new_residual;

            auto load_res_all = [&](int buf, int k_col) { aiu_load_res_all_k64<H, M, K, ASwizzle>(smem.p1.inputs[buf][0], res_tile_ptr, rem_rows, k_col); };
            auto load_x = [&](int buf, int k_col) { aiu_load_x_k64<H, M, K, ASwizzle>(smem.p1.x_scratch[buf], x_tile_ptr, rem_rows, k_col); };
            auto load_b_pair = [&](__ppu_bfloat16* dest, int k_off) { aiu_load_fn_pair_k64<H, K, ASwizzle, true>(dest, fn_ptr, k_off); };

            // =========================================================================
            // Symmetric 256T 2-barrier/kb Phase 1: weights[0..3] at B1, HOL-unblocked res+x(nxt) in Stage 1a, zero-nop stage2_1ki_asm
            // =========================================================================
            if (tid == 32) {
                load_res_all(0, begin * K);
                load_x(0, begin * K);
            }
            if (warp == 1) cute::cp_async_fence();

            const int w_grp = warp & 3;
            const int p_half = (warp >> 2) * 2;
            const int g = lane >> 2;
            const int s = lane & 3;
            const bool swap_b = ((g < 4) ^ (s == 1));
            uint32_t b0_arr[2], b1_arr[2], l0_arr[2], l1_arr[2];
            if constexpr (!Fp32Res) {
                #pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
                    const int pair_idx = p_half + pi;
                    const int b_tok = row_base + w_grp * 8 + pair_idx + (g >> 2) * 4;
                    const int b_route = g & 3;
                    float f0 = 0.f, f1 = 0.f;
                    if (!TailRows || b_tok < tokens) {
                        if (s == 0) {
                            f0 = a.post[int64_t(b_tok) * 4 + b_route];
                            f1 = a.comb[int64_t(b_tok) * 16 + 0 * 4 + b_route];
                        } else if (s == 1) {
                            f0 = a.comb[int64_t(b_tok) * 16 + 1 * 4 + b_route];
                            f1 = a.comb[int64_t(b_tok) * 16 + 2 * 4 + b_route];
                        } else if (s == 2) {
                            f0 = a.comb[int64_t(b_tok) * 16 + 3 * 4 + b_route];
                        }
                    }
                    const __ppu_bfloat162 bh_p = DG_FLOATS2BF162_RN(f0, f1);
                    const float2 bhf = DG_BF1622FLOAT2(bh_p);
                    const __ppu_bfloat162 bl_p = DG_FLOATS2BF162_RN(f0 - bhf.x, f1 - bhf.y);
                    const uint32_t bh = *reinterpret_cast<const uint32_t*>(&bh_p);
                    const uint32_t bl = *reinterpret_cast<const uint32_t*>(&bl_p);
                    b0_arr[pi] = swap_b ? bh : 0u;
                    b1_arr[pi] = swap_b ? 0u : bh;
                    l0_arr[pi] = swap_b ? bl : 0u;
                    l1_arr[pi] = swap_b ? 0u : bl;
                }
            }

            const int cw_row = w_grp * 8 + p_half + ((lane >> 3) & 1) + ((lane >> 4) << 2);
            const int cw_g = lane & 7;
            const int cw_tok = row_base + cw_row;
            const float4 pre_v = (!TailRows || cw_tok < tokens)
                ? *reinterpret_cast<const float4*>(a.pre + int64_t(cw_tok) * 4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 post_v = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 comb_r0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 comb_r1 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 comb_r2 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 comb_r3 = make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (Fp32Res) {
                if (!TailRows || cw_tok < tokens) {
                    post_v = *reinterpret_cast<const float4*>(a.post + int64_t(cw_tok) * 4);
                    const float* cp = a.comb + int64_t(cw_tok) * 16;
                    comb_r0 = *reinterpret_cast<const float4*>(cp + 0);
                    comb_r1 = *reinterpret_cast<const float4*>(cp + 4);
                    comb_r2 = *reinterpret_cast<const float4*>(cp + 8);
                    comb_r3 = *reinterpret_cast<const float4*>(cp + 12);
                }
            }

            const uint32_t base_off0 = uint32_t(w_grp * 1024 + g * 16) ^ ((warp >> 2) ? 0x120u : 0x000u);
            const uint32_t base_ld0  = (s == 1) ? (base_off0 ^ 0x240u) : base_off0;
            const uint32_t base_dst  = ((s < 2) ? base_off0 : (base_off0 ^ 0x240u)) ^ ((s & 1) ? 0x020u : 0x000u);
            const uint32_t src0_base0 = smem_u32((s == 0) ? smem.p1.x_scratch[0] : (s == 1) ? smem.p1.inputs[0][1] : smem.p1.inputs[0][3]);
            const uint32_t src1_base0 = smem_u32((s == 1) ? smem.p1.inputs[0][2] : smem.p1.inputs[0][0]);
            const uint32_t dst_e_base0 = smem_u32((s & 1) ? smem.p1.inputs[0][2] : smem.p1.inputs[0][0]);
            const uint32_t dst_o_base0 = smem_u32((s & 1) ? smem.p1.inputs[0][3] : smem.p1.inputs[0][1]);
            const uint32_t src0_stride = (s == 0) ? uint32_t(M * K * 2) : uint32_t(4 * M * K * 2);

            const int mw = warp >> 2;
            const int kw = warp & 3;
            const int tile_id = lane >> 3, lr = lane & 7;
            int a_row = mw * 16 + (tile_id & 1) * 8 + lr;
            int a_swz = (a_row & 7) * 8;
            int b16_n = (tile_id >> 1) * 8 + lr;
            int b16_swz = (b16_n & 7) * 8;
            int a_col = (kw * 16 + (tile_id >> 1) * 8) ^ a_swz;
            int b_col = (kw * 16 + (tile_id & 1) * 8) ^ b16_swz;
            // Pin the k-block loop invariants with a convergent warp shuffle on p76 (SchedMode==0)
            // so the backend cannot rematerialize them inside the hot loop; skip on SchedMode!=0
            // to keep S=4/S=8 + FuseFn within 128 VGPRs with zero local stack spill.
            if constexpr (SchedMode == 0) {
                a_row = __shfl_sync(0xffffffff, a_row, lane);
                a_swz = __shfl_sync(0xffffffff, a_swz, lane);
                b16_n = __shfl_sync(0xffffffff, b16_n, lane);
                b16_swz = __shfl_sync(0xffffffff, b16_swz, lane);
                a_col = __shfl_sync(0xffffffff, a_col, lane);
                b_col = __shfl_sync(0xffffffff, b_col, lane);
            }

            float acc[8] = {}, acc_tail[8] = {}, sq_mat[8] = {};
            float usq_acc = 0.f;

            #pragma unroll 1
            for (int kb = begin; kb < end; ++kb) {
                const int cur = (kb - begin) & 1;
                const int nxt = cur ^ 1;
                if (warp == 1) cute::cp_async_wait<0>();
                __ppu_barrier_sync_defer(1, 256, 1);


                if (tid == 0) {
                    load_b_pair(smem.p1.weights[0], 0 * H + kb * K);
                    load_b_pair(smem.p1.weights[1], 1 * H + kb * K);
                    load_b_pair(smem.p1.weights[2], 2 * H + kb * K);
                    load_b_pair(smem.p1.weights[3], 3 * H + kb * K);
                }
                if (warp == 0) cute::cp_async_fence();

                if constexpr (Fp32Res) {
                    // Exact 24-bit FP32 FMA for new_residual (matching e04c9b1 t<=1024 precision with zero cancellation loss).
                    // Global stores + exact FP32 Pre-Mix + __stbl(u_grp) are overlapped with Stage 2 route==0 below.
                    const uint32_t smem_off = uint32_t(cw_row * K + ((cw_g ^ (cw_row & 7)) * 8)) * 2u;
                    const uint4 rx = ld_smem_v4(smem_u32(smem.p1.x_scratch[cur]) + smem_off);
                    const uint4 r0 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][0]) + smem_off);
                    const uint4 r1 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][1]) + smem_off);
                    const uint4 r2 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][2]) + smem_off);
                    const uint4 r3 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][3]) + smem_off);
                    if (kb + 1 < end) {
                        if (tid == 32) {
                            load_res_all(nxt, (kb + 1) * K);
                            load_x(nxt, (kb + 1) * K);
                        }
                        if (warp == 1) cute::cp_async_fence();
                    }
                    const auto* px  = reinterpret_cast<const __ppu_bfloat162*>(&rx);
                    const auto* pr0 = reinterpret_cast<const __ppu_bfloat162*>(&r0);
                    const auto* pr1 = reinterpret_cast<const __ppu_bfloat162*>(&r1);
                    const auto* pr2 = reinterpret_cast<const __ppu_bfloat162*>(&r2);
                    const auto* pr3 = reinterpret_cast<const __ppu_bfloat162*>(&r3);
                    uint4 v0, v1, v2, v3;
                    auto* q0 = reinterpret_cast<__ppu_bfloat162*>(&v0);
                    auto* q1 = reinterpret_cast<__ppu_bfloat162*>(&v1);
                    auto* q2 = reinterpret_cast<__ppu_bfloat162*>(&v2);
                    auto* q3 = reinterpret_cast<__ppu_bfloat162*>(&v3);
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const float2 fx = prefill_bf162_to_float2(px[z]);
                        const float2 f0 = prefill_bf162_to_float2(pr0[z]);
                        const float2 f1 = prefill_bf162_to_float2(pr1[z]);
                        const float2 f2 = prefill_bf162_to_float2(pr2[z]);
                        const float2 f3 = prefill_bf162_to_float2(pr3[z]);
                        const float o0x = fmaf(comb_r3.x, f3.x, fmaf(comb_r2.x, f2.x, fmaf(comb_r1.x, f1.x, fmaf(comb_r0.x, f0.x, post_v.x * fx.x))));
                        const float o0y = fmaf(comb_r3.x, f3.y, fmaf(comb_r2.x, f2.y, fmaf(comb_r1.x, f1.y, fmaf(comb_r0.x, f0.y, post_v.x * fx.y))));
                        const float o1x = fmaf(comb_r3.y, f3.x, fmaf(comb_r2.y, f2.x, fmaf(comb_r1.y, f1.x, fmaf(comb_r0.y, f0.x, post_v.y * fx.x))));
                        const float o1y = fmaf(comb_r3.y, f3.y, fmaf(comb_r2.y, f2.y, fmaf(comb_r1.y, f1.y, fmaf(comb_r0.y, f0.y, post_v.y * fx.y))));
                        const float o2x = fmaf(comb_r3.z, f3.x, fmaf(comb_r2.z, f2.x, fmaf(comb_r1.z, f1.x, fmaf(comb_r0.z, f0.x, post_v.z * fx.x))));
                        const float o2y = fmaf(comb_r3.z, f3.y, fmaf(comb_r2.z, f2.y, fmaf(comb_r1.z, f1.y, fmaf(comb_r0.z, f0.y, post_v.z * fx.y))));
                        const float o3x = fmaf(comb_r3.w, f3.x, fmaf(comb_r2.w, f2.x, fmaf(comb_r1.w, f1.x, fmaf(comb_r0.w, f0.x, post_v.w * fx.x))));
                        const float o3y = fmaf(comb_r3.w, f3.y, fmaf(comb_r2.w, f2.y, fmaf(comb_r1.w, f1.y, fmaf(comb_r0.w, f0.y, post_v.w * fx.y))));
                        q0[z] = DG_FLOATS2BF162_RN(o0x, o0y);
                        q1[z] = DG_FLOATS2BF162_RN(o1x, o1y);
                        q2[z] = DG_FLOATS2BF162_RN(o2x, o2y);
                        q3[z] = DG_FLOATS2BF162_RN(o3x, o3y);
                    }
                    st_smem_v4(smem_u32(smem.p1.inputs[cur][0]) + smem_off, v0.x, v0.y, v0.z, v0.w);
                    st_smem_v4(smem_u32(smem.p1.inputs[cur][1]) + smem_off, v1.x, v1.y, v1.z, v1.w);
                    st_smem_v4(smem_u32(smem.p1.inputs[cur][2]) + smem_off, v2.x, v2.y, v2.z, v2.w);
                    st_smem_v4(smem_u32(smem.p1.inputs[cur][3]) + smem_off, v3.x, v3.y, v3.z, v3.w);
                } else {
                {
                    const uint32_t cur_in = cur ? uint32_t(4 * M * K * 2) : 0u;
                    const uint32_t tc_src0_base = src0_base0 + (cur ? src0_stride : 0u);
                    const uint32_t tc_src1_base = src1_base0 + cur_in;
                    const uint32_t tc_dst_even_base = dst_e_base0 + cur_in;
                    const uint32_t tc_dst_odd_base  = dst_o_base0 + cur_in;
                    #pragma unroll 2
                    for (int pi = 0; pi < 2; ++pi) {
                        const uint32_t swz_p = (pi == 0) ? 0x000u : 0x090u;
                        const uint32_t ld_o0 = base_ld0 ^ swz_p;
                        const uint32_t ld_o1 = ld_o0 ^ 0x240u;
                        const uint4 u0_a = ld_smem_v4(tc_src0_base + ld_o0);
                        const uint4 u0_b = ld_smem_v4(tc_src1_base + ld_o0);
                        const uint4 u1_a = ld_smem_v4(tc_src0_base + ld_o1);
                        const uint4 u1_b = ld_smem_v4(tc_src1_base + ld_o1);
                        if (pi == 0 && kb + 1 < end) {
                            if (tid == 32) {
                                load_res_all(nxt, (kb + 1) * K);
                                load_x(nxt, (kb + 1) * K);
                            }
                            if (warp == 1) cute::cp_async_fence();
                        }
                        const uint32_t b0 = b0_arr[pi], b1 = b1_arr[pi];
                        const uint32_t l0 = l0_arr[pi], l1 = l1_arr[pi];
                        const uint32_t a00 = __byte_perm(u0_a.x, u0_b.x, 0x5410);
                        const uint32_t a01 = __byte_perm(u0_a.x, u0_b.x, 0x7632);
                        const uint32_t a02 = __byte_perm(u1_a.x, u1_b.x, 0x5410);
                        const uint32_t a03 = __byte_perm(u1_a.x, u1_b.x, 0x7632);
                        const uint32_t a10 = __byte_perm(u0_a.y, u0_b.y, 0x5410);
                        const uint32_t a11 = __byte_perm(u0_a.y, u0_b.y, 0x7632);
                        const uint32_t a12 = __byte_perm(u1_a.y, u1_b.y, 0x5410);
                        const uint32_t a13 = __byte_perm(u1_a.y, u1_b.y, 0x7632);
                        float d0=0.f,d1=0.f,d2=0.f,d3=0.f,e0=0.f,e1=0.f,e2=0.f,e3=0.f;
                        primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a00, a01, a02, a03, b0, b1);
                        primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a10, a11, a12, a13, b0, b1);
                        primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a00, a01, a02, a03, l0, l1);
                        primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a10, a11, a12, a13, l0, l1);
                        const uint32_t a20 = __byte_perm(u0_a.z, u0_b.z, 0x5410);
                        const uint32_t a21 = __byte_perm(u0_a.z, u0_b.z, 0x7632);
                        const uint32_t a22 = __byte_perm(u1_a.z, u1_b.z, 0x5410);
                        const uint32_t a23 = __byte_perm(u1_a.z, u1_b.z, 0x7632);
                        const uint32_t a30 = __byte_perm(u0_a.w, u0_b.w, 0x5410);
                        const uint32_t a31 = __byte_perm(u0_a.w, u0_b.w, 0x7632);
                        const uint32_t a32 = __byte_perm(u1_a.w, u1_b.w, 0x5410);
                        const uint32_t a33 = __byte_perm(u1_a.w, u1_b.w, 0x7632);
                        const uint32_t oe0 = bf2_u32(d0, d2), oo0 = bf2_u32(d1, d3);
                        const uint32_t oe1 = bf2_u32(e0, e2), oo1 = bf2_u32(e1, e3);
                        d0=0.f;d1=0.f;d2=0.f;d3=0.f;e0=0.f;e1=0.f;e2=0.f;e3=0.f;
                        primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a20, a21, a22, a23, b0, b1);
                        primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a30, a31, a32, a33, b0, b1);
                        primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a20, a21, a22, a23, l0, l1);
                        primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a30, a31, a32, a33, l0, l1);
                        const uint32_t oe2 = bf2_u32(d0, d2), oo2 = bf2_u32(d1, d3);
                        const uint32_t oe3 = bf2_u32(e0, e2), oo3 = bf2_u32(e1, e3);
                        const uint32_t dst_off = base_dst ^ swz_p;
                        st_smem_v4(tc_dst_even_base + dst_off, oe0, oe1, oe2, oe3);
                        st_smem_v4(tc_dst_odd_base  + dst_off, oo0, oo1, oo2, oo3);
                    }
                }

                __syncwarp();
                if (!TailRows || cw_tok < tokens) {
                    const uint32_t smem_off = uint32_t(cw_row * K + ((cw_g ^ (cw_row & 7)) * 8)) * 2u;
                    uint4 v0 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][0]) + smem_off);
                    uint4 v1 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][1]) + smem_off);
                    uint4 v2 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][2]) + (smem_off ^ 0x20u));
                    uint4 v3 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][3]) + (smem_off ^ 0x20u));
                    __ppu_bfloat16* nr_base = new_res_ptr + int64_t(cw_tok) * (4 * H) + kb * K + cw_g * 8;
                    tix::st_global_wt_v4(nr_base + H,     v1);
                    tix::st_global_wt_v4(nr_base,         v0);
                    tix::st_global_wt_v4(nr_base + 3 * H, v3);
                    tix::st_global_wt_v4(nr_base + 2 * H, v2);
                    const auto* p0 = reinterpret_cast<const __ppu_bfloat162*>(&v0);
                    const auto* p1 = reinterpret_cast<const __ppu_bfloat162*>(&v1);
                    const auto* p2 = reinterpret_cast<const __ppu_bfloat162*>(&v2);
                    const auto* p3 = reinterpret_cast<const __ppu_bfloat162*>(&v3);
                    uint4 vu;
                    auto* yv = reinterpret_cast<__ppu_bfloat162*>(&vu);
                    float uu = usq_acc;
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const float2 f0 = prefill_bf162_to_float2(p0[z]);
                        const float2 f1 = prefill_bf162_to_float2(p1[z]);
                        const float2 f2 = prefill_bf162_to_float2(p2[z]);
                        const float2 f3 = prefill_bf162_to_float2(p3[z]);
                        const float ux = fmaf(f3.x, pre_v.w, fmaf(f2.x, pre_v.z, fmaf(f1.x, pre_v.y, f0.x * pre_v.x)));
                        const float uy = fmaf(f3.y, pre_v.w, fmaf(f2.y, pre_v.z, fmaf(f1.y, pre_v.y, f0.y * pre_v.x)));
                        const __ppu_bfloat162 yb = DG_FLOATS2BF162_RN(ux, uy);
                        yv[z] = yb;
                        const float2 yf = prefill_bf162_to_float2(yb);
                        uu = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, uu));
                    }
                    usq_acc = uu;
                    __stbl(reinterpret_cast<uint4*>(u_grp + int64_t(cw_row) * H + kb * K + cw_g * 8), vu);
                }
                }

                // Barrier 2: wait weights[0..3]
                if (warp == 0) cute::cp_async_wait<0>();
                __ppu_barrier_sync_defer(1, 256, 1);

                #pragma unroll
                for (int route = 0; route < 4; ++route) {
                    const __ppu_bfloat16* sA = smem.p1.inputs[cur][route];
                    const __ppu_bfloat16* sB = smem.p1.weights[route];
                    stage2_1ki_asm(sq_mat, acc, acc_tail,
                        smem_u32(sA + a_row * K + ((!Fp32Res && route >= 2) ? (a_col ^ 16) : a_col)),
                        smem_u32(sB + b16_n * K + b_col),
                        smem_u32(sB + 16 * K + b16_n * K + b_col),
                        smem_u32(sB + 32 * K + b16_n * K + b_col));
                    if constexpr (Fp32Res) {
                        if (route == 0 && (!TailRows || cw_tok < tokens)) {
                            const uint32_t smem_off = uint32_t(cw_row * K + ((cw_g ^ (cw_row & 7)) * 8)) * 2u;
                            const uint4 v0 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][0]) + smem_off);
                            const uint4 v1 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][1]) + smem_off);
                            const uint4 v2 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][2]) + smem_off);
                            const uint4 v3 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][3]) + smem_off);
                            __ppu_bfloat16* nr_base = new_res_ptr + int64_t(cw_tok) * (4 * H) + kb * K + cw_g * 8;
                            tix::st_global_wt_v4(nr_base + H,     v1);
                            tix::st_global_wt_v4(nr_base,         v0);
                            tix::st_global_wt_v4(nr_base + 3 * H, v3);
                            tix::st_global_wt_v4(nr_base + 2 * H, v2);
                            const auto* p0 = reinterpret_cast<const __ppu_bfloat162*>(&v0);
                            const auto* p1 = reinterpret_cast<const __ppu_bfloat162*>(&v1);
                            const auto* p2 = reinterpret_cast<const __ppu_bfloat162*>(&v2);
                            const auto* p3 = reinterpret_cast<const __ppu_bfloat162*>(&v3);
                            uint4 vu;
                            auto* yv = reinterpret_cast<__ppu_bfloat162*>(&vu);
                            float uu = usq_acc;
                            #pragma unroll
                            for (int z = 0; z < 4; ++z) {
                                const float2 f0 = prefill_bf162_to_float2(p0[z]);
                                const float2 f1 = prefill_bf162_to_float2(p1[z]);
                                const float2 f2 = prefill_bf162_to_float2(p2[z]);
                                const float2 f3 = prefill_bf162_to_float2(p3[z]);
                                const float ux = fmaf(f3.x, pre_v.w, fmaf(f2.x, pre_v.z, fmaf(f1.x, pre_v.y, f0.x * pre_v.x)));
                                const float uy = fmaf(f3.y, pre_v.w, fmaf(f2.y, pre_v.z, fmaf(f1.y, pre_v.y, f0.y * pre_v.x)));
                                const __ppu_bfloat162 yb = DG_FLOATS2BF162_RN(ux, uy);
                                yv[z] = yb;
                                const float2 yf = prefill_bf162_to_float2(yb);
                                uu = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, uu));
                            }
                            usq_acc = uu;
                            __stbl(reinterpret_cast<uint4*>(u_grp + int64_t(cw_row) * H + kb * K + cw_g * 8), vu);
                        }
                    }
                }
            }

            __ppu_barrier_sync_defer(0, 256, 1);
            auto* red = reinterpret_cast<float (*)[M][P26]>(&smem.p1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = mw * 16 + (i & 1) * 8 + g;
                const int c = (i >> 1) * 8 + s * 2;
                red[kw][row][c]     = acc[i * 2];
                red[kw][row][c + 1] = acc[i * 2 + 1];
            }
            red[kw][mw * 16 + g][16 + s * 2]         = acc_tail[0] + acc_tail[4];
            red[kw][mw * 16 + g][16 + s * 2 + 1]     = acc_tail[1] + acc_tail[5];
            red[kw][mw * 16 + 8 + g][16 + s * 2]     = acc_tail[2] + acc_tail[6];
            red[kw][mw * 16 + 8 + g][16 + s * 2 + 1] = acc_tail[3] + acc_tail[7];
            if (s == (g >> 1)) {
                red[kw][mw * 16 + g][24]     = (g & 1) ? sq_mat[1]  : sq_mat[0];
                red[kw][mw * 16 + 8 + g][24] = (g & 1) ? sq_mat[7]  : sq_mat[6];
            }
            {
                float uu = usq_acc;
                uu += __shfl_xor_sync(0xffffffff, uu, 1);
                uu += __shfl_xor_sync(0xffffffff, uu, 2);
                uu += __shfl_xor_sync(0xffffffff, uu, 4);
                if ((lane & 7) == 0) {
                    red[0][cw_row][25] = uu;
                    red[1][cw_row][25] = 0.f;
                    red[2][cw_row][25] = 0.f;
                    red[3][cw_row][25] = 0.f;
                }
            }
            float* p_dst = partials_grp + split * (M * P26);
            __ppu_barrier_sync_defer(0, 256, 1);
            for (int idx = tid; idx < M * P26; idx += 256) {
                const int r = idx / P26;
                const int c = idx % P26;
                __stbl(p_dst + r * P26 + c, red[0][r][c] + red[1][r][c] + red[2][r][c] + red[3][r][c]);
            }
        } // end Phase 1

        phase_barrier_llc_u64<S>(a.counters, tid, group_id, true);

        // ==================== PHASE 2 (All 8 warps = 256T!) ====================
        {
            constexpr bool NeedSecondPass = StoreFP8 && PerTokenFP8;
            static constexpr bool CompactTokenOnly = (!StoreBF16 && StoreFP8 && PerTokenFP8 && !StoreFP4);
            static constexpr bool StageWeights = (S == 2) && NeedSecondPass && StoreBF16 && !StoreFP4;
            static constexpr int RegVectors = StageWeights ? 10 : (CompactTokenOnly ? 4 : 5);
            auto* p2_extra = reinterpret_cast<uint4 (*)[256]>(&smem);
            int p2_tid = tid;
            int p2_mb = mb;
            asm volatile("" : "+r"(p2_tid), "+r"(p2_mb));
            const int p2_warp = p2_tid >> 5;
            const int p2_lane = p2_tid & 31;
            const int h_lane = p2_lane * 8;
            const float sink_eps = a.sink_eps;
            const float* __restrict__ w_ptr = a.weight_scaled;
            __ppu_bfloat16* __restrict__ y_base = a.y;
            uint8_t* __restrict__ y_fp8_base = a.y_fp8;
            uint8_t* __restrict__ y_fp4_base = a.y_fp4;
            uint8_t* sf_row = smem.p2.sf[p2_warp];
            uint8_t* sf_ptr = &sf_row[p2_lane >> 2];
            float* w_smem = reinterpret_cast<float*>(&p2_extra[10][0]);
            if constexpr (StageWeights) {
                #pragma unroll
                for (int c = 0; c < H / 1024; ++c) {
                    const int idx = (c * 256 + p2_tid) * 4;
                    const float4 wv = *reinterpret_cast<const float4*>(w_ptr + idx);
                    st_smem_v4(smem_u32(w_smem + idx), __float_as_uint(wv.x), __float_as_uint(wv.y),
                               __float_as_uint(wv.z), __float_as_uint(wv.w));
                }
            }
            const float* w_eff = StageWeights ? w_smem : w_ptr;

            auto write_fp8_fp4_vec = [&](uint32_t biased_exp, uint8_t* fp8_dst, uint8_t* fp4_dst,
                                         uint4 v_out, float inv) {
                const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&v_out);
                const float2 f0 = DG_BF1622FLOAT2(pairs[0]);
                const float2 f1 = DG_BF1622FLOAT2(pairs[1]);
                const float2 f2 = DG_BF1622FLOAT2(pairs[2]);
                const float2 f3 = DG_BF1622FLOAT2(pairs[3]);
                if constexpr (StoreFP8) {
                    uint2 packed;
                    packed.x = __hg_fp8x4_e4m3(make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv)).__x;
                    packed.y = __hg_fp8x4_e4m3(make_float4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv)).__x;
                    tix::st_global_wt_v2(fp8_dst, packed);
                }
                if constexpr (StoreFP4) {
                    const float scale_f32 = __uint_as_float((254u - biased_exp) << 23);
                    const uint32_t fp4_word = tix::cvt_rte_fp4x8_f32_packed(
                        f0.x * scale_f32, f0.y * scale_f32, f1.x * scale_f32, f1.y * scale_f32,
                        f2.x * scale_f32, f2.y * scale_f32, f3.x * scale_f32, f3.y * scale_f32);
                    tix::st_global_wt_u32(fp4_dst, fp4_word);
                }
            };

            uint4 token_values[NeedSecondPass ? RegVectors : 1];
            bool has_prev = false;
            uint8_t* prev_fp8_dst = nullptr;
            uint8_t* prev_fp4_dst = nullptr;
            float prev_inv = 0.f;

            if constexpr (S == 2) {
                const int row0 = split * 16 + p2_warp;
                const int row1 = split * 16 + 8 + p2_warp;
                const int t0 = p2_mb * M + row0;
                const int t1 = p2_mb * M + row1;
                const bool valid0 = !TailRows || t0 < tokens;
                const bool valid1 = !TailRows || t1 < tokens;

                float norm_inv0 = 0.f, norm_inv1 = 0.f, c_dual = 0.f;
                {
                    float v0 = 0.f, v1 = 0.f;
                    if (p2_lane < 26) {
                        const float* p_tok0 = partials_grp + row0 * P26;
                        const float* p_tok1 = partials_grp + row1 * P26;
                        v0 = __ldbl(p_tok0 + 0 * M * P26 + p2_lane) + __ldbl(p_tok0 + 1 * M * P26 + p2_lane);
                        v1 = __ldbl(p_tok1 + 0 * M * P26 + p2_lane) + __ldbl(p_tok1 + 1 * M * P26 + p2_lane);
                    }
                    const float sq0 = __shfl_sync(0xffffffff, v0, 24);
                    const float usq0 = __shfl_sync(0xffffffff, v0, 25);
                    const float sq1 = __shfl_sync(0xffffffff, v1, 24);
                    const float usq1 = __shfl_sync(0xffffffff, v1, 25);
                    const float coeff_inv0 = rsqrtf(sq0 / float(4 * H) + a.hc_eps);
                    const float coeff_inv1 = rsqrtf(sq1 / float(4 * H) + a.hc_eps);
                    norm_inv0 = rsqrtf(usq0 / float(H) + a.norm_eps);
                    norm_inv1 = rsqrtf(usq1 / float(H) + a.norm_eps);
                    asm volatile("" : "+f"(norm_inv0), "+f"(norm_inv1));

                    float vs0 = 0.f, vs1 = 0.f;
                    if (p2_lane < 24) {
                        const float sc = a.scales[p2_lane < 4 ? 0 : p2_lane < 8 ? 1 : 2];
                        const float bs = a.bases[p2_lane];
                        vs0 = fmaf(v0 * coeff_inv0, sc, bs);
                        vs1 = fmaf(v1 * coeff_inv1, sc, bs);
                    }
                    if (p2_lane < 8) {
                        if (valid0) {
                            const float sig0 = __ppu_sgmdf(vs0);
                            if (p2_lane < 4) a.new_pre[int64_t(t0) * 4 + p2_lane] = sig0 + a.pre_eps;
                            else a.new_post[int64_t(t0) * 4 + p2_lane - 4] = sig0 * a.post_scale;
                        }
                        if (valid1) {
                            const float sig1 = __ppu_sgmdf(vs1);
                            if (p2_lane < 4) a.new_pre[int64_t(t1) * 4 + p2_lane] = sig1 + a.pre_eps;
                            else a.new_post[int64_t(t1) * 4 + p2_lane - 4] = sig1 * a.post_scale;
                        }
                    }
                    const int src_lane = (p2_lane & 15) + 8;
                    const float c0_init = __shfl_sync(0xffffffff, vs0, src_lane);
                    const float c1_init = __shfl_sync(0xffffffff, vs1, src_lane);
                    c_dual = (p2_lane < 16) ? c0_init : c1_init;
                    float mx = fmaxf(c_dual, __shfl_xor_sync(0xffffffff, c_dual, 1, 16));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2, 16));
                    c_dual = expf(c_dual - mx);
                    float sum = c_dual + __shfl_xor_sync(0xffffffff, c_dual, 1, 16);
                    sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
                    c_dual = fmaf(c_dual, __ppu_rcpf(sum), sink_eps);
                }

                auto run_tok = [&](int row, float norm_inv, auto has_prev_tag, auto run_sink_tag) {
                    constexpr bool HasPrevConst = decltype(has_prev_tag)::value;
                    constexpr bool RunSinkConst = decltype(run_sink_tag)::value;
                    const int t = p2_mb * M + row;
                    const bool valid = !TailRows || t < tokens;
                    const auto* u_row = u_grp + int64_t(row) * H + h_lane;
                    auto* y_row = StoreBF16 ? (y_base + int64_t(valid ? t : (tokens - 1)) * H + h_lane) : nullptr;
                    uint8_t* fp4_row = StoreFP4 ? (y_fp4_base + int64_t(valid ? t : (tokens - 1)) * (H / 2) + (h_lane >> 1)) : nullptr;

                    uint4 in0 = __ldbl(reinterpret_cast<const uint4*>(u_row + 0 * 256));
                    uint4 in1 = __ldbl(reinterpret_cast<const uint4*>(u_row + 1 * 256));
                    uint4 in2 = {};
                    uint4 in3 = {};
                    float4 w0_p = {}, w1_p = {};
                    if constexpr (!CompactTokenOnly) {
                        in2 = __ldbl(reinterpret_cast<const uint4*>(u_row + 2 * 256));
                        if constexpr (!HasPrevConst) {
                            in3 = __ldbl(reinterpret_cast<const uint4*>(u_row + 3 * 256));
                        }
                        const int w_base = p2_lane * 4;
                        w0_p = *reinterpret_cast<const float4*>(w_eff + w_base);
                        w1_p = *reinterpret_cast<const float4*>(w_eff + w_base + 128);
                    }

                    float c = c_dual;
                    uint32_t token_amax_u = 0u;
                    uint32_t cur_old_be = 0u;
                    if constexpr (HasPrevConst && StoreFP4) {
                        cur_old_be = sf_ptr[0];
                    }
                    #pragma unroll
                    for (int iter = 0; iter < Iters; ++iter) {
                        float4 w0, w1;
                        if constexpr (CompactTokenOnly) {
                            const int w_base = iter * 256 + p2_lane * 4;
                            w0 = *reinterpret_cast<const float4*>(w_ptr + w_base);
                            w1 = *reinterpret_cast<const float4*>(w_ptr + w_base + 128);
                        } else {
                            w0 = w0_p; w1 = w1_p;
                        }
                        const uint4 input = CompactTokenOnly
                            ? (((iter & 1) == 0) ? in0 : in1)
                            : ((!HasPrevConst)
                                ? (((iter & 3) == 0) ? in0 : (((iter & 3) == 1) ? in1 : (((iter & 3) == 2) ? in2 : in3)))
                                : ((iter % 3 == 0) ? in0 : ((iter % 3 == 1) ? in1 : in2)));
                        if constexpr (RunSinkConst) {
                            if (iter > 0) {
                                c = mhc_sinkhorn_row_norm(c, sink_eps);
                            }
                        }
                        if constexpr (HasPrevConst) {
                            const uint4 old_v = (iter < RegVectors) ? token_values[iter] : p2_extra[iter - RegVectors][p2_tid];
                            uint32_t be_now = 0u;
                            if constexpr (StoreFP4) {
                                be_now = cur_old_be;
                                if (iter + 1 < Iters) cur_old_be = sf_ptr[(iter + 1) * 8];
                            }
                            write_fp8_fp4_vec(be_now, prev_fp8_dst + iter * 256,
                                              StoreFP4 ? (prev_fp4_dst + iter * 128) : nullptr,
                                              old_v, prev_inv);
                        }
                        const uint4 output = mhc_rmsnorm_vec8(input, norm_inv, w0, w1);
                        if constexpr (StoreBF16) {
                            if (valid) tix::st_global_wt_v4(y_row + iter * 256, output);
                        }
                        if constexpr (CompactTokenOnly) {
                            if (iter + 2 < Iters) {
                                uint4 nxt_in = __ldbl(reinterpret_cast<const uint4*>(u_row + (iter + 2) * 256));
                                if ((iter & 1) == 0) in0 = nxt_in;
                                else in1 = nxt_in;
                            }
                        } else if constexpr (!HasPrevConst) {
                            if (iter + 1 < Iters) {
                                const int w_base = (iter + 1) * 256 + p2_lane * 4;
                                w0_p = *reinterpret_cast<const float4*>(w_eff + w_base);
                                w1_p = *reinterpret_cast<const float4*>(w_eff + w_base + 128);
                            }
                            if (iter + 4 < Iters) {
                                uint4 nxt_in = __ldbl(reinterpret_cast<const uint4*>(u_row + (iter + 4) * 256));
                                if ((iter & 3) == 0) in0 = nxt_in;
                                else if ((iter & 3) == 1) in1 = nxt_in;
                                else if ((iter & 3) == 2) in2 = nxt_in;
                                else in3 = nxt_in;
                            }
                        } else {
                            if (iter + 1 < Iters) {
                                const int w_base = (iter + 1) * 256 + p2_lane * 4;
                                w0_p = *reinterpret_cast<const float4*>(w_eff + w_base);
                                w1_p = *reinterpret_cast<const float4*>(w_eff + w_base + 128);
                            }
                            if (iter + 3 < Iters) {
                                uint4 nxt_in = __ldbl(reinterpret_cast<const uint4*>(u_row + (iter + 3) * 256));
                                if (iter % 3 == 0) in0 = nxt_in;
                                else if (iter % 3 == 1) in1 = nxt_in;
                                else in2 = nxt_in;
                            }
                        }
                        if constexpr (NeedSecondPass) {
                            const uint32_t local_amax = bf16x8_amax_u16(output);
                            token_amax_u = max(token_amax_u, local_amax);
                            if constexpr (StoreFP4) {
                                const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                                if ((p2_lane & 3) == 0) sf_ptr[iter * 8] = static_cast<uint8_t>(biased_exp);
                            }
                            if (iter < RegVectors) token_values[iter] = output;
                            else p2_extra[iter - RegVectors][p2_tid] = output;
                        } else if constexpr (StoreFP4) {
                            const uint32_t local_amax = bf16x8_amax_u16(output);
                            const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                            if ((p2_lane & 3) == 0) sf_ptr[iter * 8] = static_cast<uint8_t>(biased_exp);
                            if (valid) {
                                write_fp8_fp4_vec(biased_exp, nullptr, fp4_row + iter * 128, output, 0.f);
                            }
                        }

                        if constexpr (RunSinkConst) {
                            c = mhc_sinkhorn_col_norm(c, sink_eps);
                        }
                    }

                    if constexpr (RunSinkConst) {
                        if (p2_lane < 16) {
                            if (valid0) a.new_comb[int64_t(t0) * 16 + p2_lane] = c;
                        } else {
                            if (valid1) a.new_comb[int64_t(t1) * 16 + (p2_lane - 16)] = c;
                        }
                    }

                    if constexpr (NeedSecondPass) {
                        if (valid) {
                            if constexpr (StoreFP4) {
                                mhc_store_fp4_sf_full<H>(a.y_fp4_sf, sf_row, t, p2_lane);
                            }
                            #pragma unroll
                            for (int shift = 1; shift < 32; shift <<= 1) {
                                token_amax_u = max(token_amax_u, __shfl_xor_sync(0xffffffff, token_amax_u, shift));
                            }
                            float scale;
                            compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(static_cast<uint16_t>(token_amax_u))), scale, prev_inv);
                            if (p2_lane == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t) * a.sf_stride_token] = scale;
                            prev_fp8_dst = y_fp8_base + int64_t(t) * H + h_lane;
                            if constexpr (StoreFP4) {
                                prev_fp4_dst = y_fp4_base + int64_t(t) * (H / 2) + (h_lane >> 1);
                            }
                            has_prev = true;
                        } else {
                            has_prev = false;
                        }
                    } else if constexpr (StoreFP4) {
                        if (valid) {
                            mhc_store_fp4_sf_full<H>(a.y_fp4_sf, sf_row, t, p2_lane);
                        }
                    }
                };

                if constexpr (StageWeights) {
                    __syncthreads();
                }
                run_tok(row0, norm_inv0, std::false_type{}, std::true_type{});
                if constexpr (NeedSecondPass) {
                    if (!TailRows || has_prev) {
                        run_tok(row1, norm_inv1, std::true_type{}, std::false_type{});
                    } else {
                        run_tok(row1, norm_inv1, std::false_type{}, std::false_type{});
                    }
                } else {
                    run_tok(row1, norm_inv1, std::false_type{}, std::false_type{});
                }
            } else if constexpr (S == 4) {
                // 1 token/warp (8 tokens per split x 4 splits = 32 tokens/group), LaneContig weight_scaled.
                const int row0 = split * 8 + p2_warp;
                const int t0 = p2_mb * M + row0;
                const bool valid0 = !TailRows || t0 < tokens;

                float v0 = 0.f;
                if (p2_lane < 26) {
                    const float* p_tok0 = partials_grp + row0 * P26;
                    v0 = __ldbl(p_tok0 + 0 * M * P26 + p2_lane)
                       + __ldbl(p_tok0 + 1 * M * P26 + p2_lane)
                       + __ldbl(p_tok0 + 2 * M * P26 + p2_lane)
                       + __ldbl(p_tok0 + 3 * M * P26 + p2_lane);
                }
                const float sq0 = __shfl_sync(0xffffffff, v0, 24);
                const float usq0 = __shfl_sync(0xffffffff, v0, 25);
                float norm_inv0 = rsqrtf(usq0 / float(H) + a.norm_eps);
                asm volatile("" : "+f"(norm_inv0));
                float c = mhc_sinkhorn_init_1tok(v0, sq0, p2_lane, t0, valid0, H, a);

                const auto* u_row = u_grp + int64_t(row0) * H + h_lane;
                auto* y_row = StoreBF16 ? (y_base + int64_t(valid0 ? t0 : (tokens - 1)) * H + h_lane) : nullptr;
                uint8_t* fp4_row = StoreFP4 ? (y_fp4_base + int64_t(valid0 ? t0 : (tokens - 1)) * (H / 2) + (h_lane >> 1)) : nullptr;
                uint4 in0 = __ldbl(reinterpret_cast<const uint4*>(u_row + 0 * 256));
                uint4 in1 = __ldbl(reinterpret_cast<const uint4*>(u_row + 1 * 256));
                uint4 in2 = __ldbl(reinterpret_cast<const uint4*>(u_row + 2 * 256));
                uint4 in3 = __ldbl(reinterpret_cast<const uint4*>(u_row + 3 * 256));
                float4 w0_p = *reinterpret_cast<const float4*>(w_ptr + p2_lane * 4);
                float4 w1_p = *reinterpret_cast<const float4*>(w_ptr + p2_lane * 4 + 128);
                uint32_t token_amax_u = 0u;

                #pragma unroll
                for (int iter = 0; iter < Iters; ++iter) {
                    const float4 w0 = w0_p, w1 = w1_p;
                    const uint4 input = ((iter & 3) == 0) ? in0 : (((iter & 3) == 1) ? in1 : (((iter & 3) == 2) ? in2 : in3));
                    if (iter > 0) {
                        c = mhc_sinkhorn_row_norm(c, sink_eps);
                    }
                    const uint4 output = mhc_rmsnorm_vec8(input, norm_inv0, w0, w1);
                    if constexpr (StoreBF16) {
                        if (valid0) tix::st_global_wt_v4(y_row + iter * 256, output);
                    }
                    if (iter + 1 < Iters) {
                        const int w_base = (iter + 1) * 256 + p2_lane * 4;
                        w0_p = *reinterpret_cast<const float4*>(w_ptr + w_base);
                        w1_p = *reinterpret_cast<const float4*>(w_ptr + w_base + 128);
                    }
                    if (iter + 4 < Iters) {
                        uint4 nxt_in = __ldbl(reinterpret_cast<const uint4*>(u_row + (iter + 4) * 256));
                        if ((iter & 3) == 0) in0 = nxt_in;
                        else if ((iter & 3) == 1) in1 = nxt_in;
                        else if ((iter & 3) == 2) in2 = nxt_in;
                        else in3 = nxt_in;
                    }
                    if constexpr (NeedSecondPass) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        token_amax_u = max(token_amax_u, local_amax);
                        if constexpr (StoreFP4) {
                            const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                            if ((p2_lane & 3) == 0) sf_ptr[iter * 8] = static_cast<uint8_t>(biased_exp);
                        }
                        if (iter < RegVectors) token_values[iter] = output;
                        else p2_extra[iter - RegVectors][p2_tid] = output;
                    } else if constexpr (StoreFP4) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                        if ((p2_lane & 3) == 0) sf_ptr[iter * 8] = static_cast<uint8_t>(biased_exp);
                        if (valid0) {
                            write_fp8_fp4_vec(biased_exp, nullptr, fp4_row + iter * 128, output, 0.f);
                        }
                    }
                    {
                        c = mhc_sinkhorn_col_norm(c, sink_eps);
                    }
                }
                if (p2_lane < 16 && valid0) a.new_comb[int64_t(t0) * 16 + p2_lane] = c;
                if constexpr (NeedSecondPass) {
                    if (valid0) {
                        if constexpr (StoreFP4) {
                            mhc_store_fp4_sf_full<H>(a.y_fp4_sf, sf_row, t0, p2_lane);
                        }
                        #pragma unroll
                        for (int shift = 1; shift < 32; shift <<= 1) {
                            token_amax_u = max(token_amax_u, __shfl_xor_sync(0xffffffff, token_amax_u, shift));
                        }
                        float scale;
                        compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(static_cast<uint16_t>(token_amax_u))), scale, prev_inv);
                        if (p2_lane == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t0) * a.sf_stride_token] = scale;
                        prev_fp8_dst = y_fp8_base + int64_t(t0) * H + h_lane;
                        if constexpr (StoreFP4) prev_fp4_dst = y_fp4_base + int64_t(t0) * (H / 2) + (h_lane >> 1);
                        has_prev = true;
                    }
                } else if constexpr (StoreFP4) {
                    if (valid0) {
                        mhc_store_fp4_sf_full<H>(a.y_fp4_sf, sf_row, t0, p2_lane);
                    }
                }
            } else if constexpr (S == 16) {
                // S == 16: 2 tokens/CTA, 4 warps/token (qtr=0..3 owns 5 iters each -> 100% registers for RegVectors=5).
                const int tok_local = p2_warp >> 2;
                const int qtr = p2_warp & 3;
                const int iter_base = qtr * 5;
                const int row0 = split * 2 + tok_local;
                const int t0 = p2_mb * M + row0;
                const bool valid0 = !TailRows || t0 < tokens;

                float v0 = 0.f;
                const float* p_tok0 = partials_grp + row0 * P26;
                if (qtr == 0) {
                    if (p2_lane < 26) {
                        #pragma unroll
                        for (int sp = 0; sp < 16; ++sp) {
                            v0 += __ldbl(p_tok0 + sp * M * P26 + p2_lane);
                        }
                    }
                } else {
                    if (p2_lane == 25) {
                        #pragma unroll
                        for (int sp = 0; sp < 16; ++sp) {
                            v0 += __ldbl(p_tok0 + sp * M * P26 + 25);
                        }
                    }
                }
                const float sq0 = (qtr == 0) ? __shfl_sync(0xffffffff, v0, 24) : 0.f;
                const float usq0 = __shfl_sync(0xffffffff, v0, 25);
                float norm_inv0 = rsqrtf(usq0 / float(H) + a.norm_eps);
                asm volatile("" : "+f"(norm_inv0));

                float c = (qtr == 0) ? mhc_sinkhorn_init_1tok(v0, sq0, p2_lane, t0, valid0, H, a) : 0.f;

                uint8_t* sf_tok_row = smem.p2.sf[tok_local];
                uint8_t* sf_qtr_ptr = &sf_tok_row[iter_base * 8 + (p2_lane >> 2)];
                const auto* u_row = u_grp + int64_t(row0) * H + iter_base * 256 + h_lane;
                auto* y_row = StoreBF16 ? (y_base + int64_t(valid0 ? t0 : (tokens - 1)) * H + iter_base * 256 + h_lane) : nullptr;
                uint8_t* fp4_row = StoreFP4 ? (y_fp4_base + int64_t(valid0 ? t0 : (tokens - 1)) * (H / 2) + iter_base * 128 + (h_lane >> 1)) : nullptr;
                uint4 in0 = __ldbl(reinterpret_cast<const uint4*>(u_row + 0 * 256));
                uint4 in1 = __ldbl(reinterpret_cast<const uint4*>(u_row + 1 * 256));
                uint4 in2 = __ldbl(reinterpret_cast<const uint4*>(u_row + 2 * 256));
                uint4 in3 = __ldbl(reinterpret_cast<const uint4*>(u_row + 3 * 256));
                uint4 in4 = __ldbl(reinterpret_cast<const uint4*>(u_row + 4 * 256));
                uint32_t token_amax_u = 0u;
                uint32_t bexp_q[5];

                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const int w_base = (iter_base + k) * 256 + p2_lane * 4;
                    const float4 w0 = *reinterpret_cast<const float4*>(w_ptr + w_base);
                    const float4 w1 = *reinterpret_cast<const float4*>(w_ptr + w_base + 128);
                    const uint4 input = (k == 0) ? in0 : (k == 1) ? in1 : (k == 2) ? in2 : (k == 3) ? in3 : in4;
                    const uint4 output = mhc_rmsnorm_vec8(input, norm_inv0, w0, w1);
                    if constexpr (StoreBF16) {
                        if (valid0) tix::st_global_wt_v4(y_row + k * 256, output);
                    }
                    if constexpr (NeedSecondPass) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        token_amax_u = max(token_amax_u, local_amax);
                        if constexpr (StoreFP4) {
                            const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                            bexp_q[k] = biased_exp;
                            if ((p2_lane & 3) == 0) sf_qtr_ptr[k * 8] = static_cast<uint8_t>(biased_exp);
                        }
                        if (k < RegVectors) token_values[k] = output;
                        else p2_extra[k - RegVectors][p2_tid] = output;
                    } else if constexpr (StoreFP4) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                        if ((p2_lane & 3) == 0) sf_qtr_ptr[k * 8] = static_cast<uint8_t>(biased_exp);
                        if (valid0) write_fp8_fp4_vec(biased_exp, nullptr, fp4_row + k * 128, output, 0.f);
                    }
                    if (qtr == 0) {
                        #pragma unroll
                        for (int si = 0; si < 4; ++si) {
                            if (k > 0 || si > 0) {
                                c = mhc_sinkhorn_row_norm(c, sink_eps);
                            }
                            c = mhc_sinkhorn_col_norm(c, sink_eps);
                        }
                    }
                }
                if (qtr == 0 && p2_lane < 16 && valid0) a.new_comb[int64_t(t0) * 16 + p2_lane] = c;
                if constexpr (StoreFP4) {
                    if (valid0) {
                        __syncwarp();
                        if (p2_lane < 10) {
                            uint32_t* sf_dst = a.y_fp4_sf + int64_t(t0) * (H / 128) + qtr * 10;
                            const uint32_t sf_word = *reinterpret_cast<const uint32_t*>(sf_tok_row + (qtr * 10 + p2_lane) * 4);
                            tix::st_global_cs_u32(sf_dst + p2_lane, sf_word);
                        }
                    }
                }
                if constexpr (NeedSecondPass) {
                    #pragma unroll
                    for (int shift = 1; shift < 32; shift <<= 1) {
                        token_amax_u = max(token_amax_u, __shfl_xor_sync(0xffffffff, token_amax_u, shift));
                    }
                    if (p2_lane == 0) reinterpret_cast<uint32_t*>(smem.p2.amax)[tok_local * 4 + qtr] = token_amax_u;
                    __ppu_barrier_sync_defer(0, 256, 1);
                    if (valid0) {
                        const uint32_t* am = reinterpret_cast<const uint32_t*>(smem.p2.amax) + tok_local * 4;
                        const uint32_t full_amax_u = max(max(am[0], am[1]), max(am[2], am[3]));
                        float scale, inv_s;
                        compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(static_cast<uint16_t>(full_amax_u))), scale, inv_s);
                        if (qtr == 0 && p2_lane == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t0) * a.sf_stride_token] = scale;
                        uint8_t* fp8_dst = StoreFP8 ? (y_fp8_base + int64_t(t0) * H + iter_base * 256 + h_lane) : nullptr;
                        uint8_t* fp4_dst = StoreFP4 ? (y_fp4_base + int64_t(t0) * (H / 2) + iter_base * 128 + (h_lane >> 1)) : nullptr;
                        #pragma unroll
                        for (int k = 0; k < 5; ++k) {
                            const uint4 v = (k < RegVectors) ? token_values[k] : p2_extra[k - RegVectors][p2_tid];
                            write_fp8_fp4_vec(StoreFP4 ? bexp_q[k] : 0u,
                                              StoreFP8 ? (fp8_dst + k * 256) : nullptr,
                                              StoreFP4 ? (fp4_dst + k * 128) : nullptr, v, inv_s);
                        }
                    }
                }
            } else {
                // S == 8: All 8 splits active with 2 warps/token (4 tokens/CTA, half=0 owns iters 0..9 + folded Sinkhorn-20,
                // half=1 owns iters 10..19), exchanging per-half amax via 32B smem.p2.amax[4][2].
                const int tok_local = p2_warp & 3;
                const int half = p2_warp >> 2;
                const int iter_base = half * 10;
                const int row0 = split * 4 + tok_local;
                const int t0 = p2_mb * M + row0;
                const bool valid0 = !TailRows || t0 < tokens;

                float v0 = 0.f;
                const float* p_tok0 = partials_grp + row0 * P26;
                if (half == 0) {
                    if (p2_lane < 26) {
                        #pragma unroll
                        for (int sp = 0; sp < 8; ++sp) {
                            v0 += __ldbl(p_tok0 + sp * M * P26 + p2_lane);
                        }
                    }
                } else {
                    if (p2_lane == 25) {
                        #pragma unroll
                        for (int sp = 0; sp < 8; ++sp) {
                            v0 += __ldbl(p_tok0 + sp * M * P26 + 25);
                        }
                    }
                }
                const float sq0 = (half == 0) ? __shfl_sync(0xffffffff, v0, 24) : 0.f;
                const float usq0 = __shfl_sync(0xffffffff, v0, 25);
                float norm_inv0 = rsqrtf(usq0 / float(H) + a.norm_eps);
                asm volatile("" : "+f"(norm_inv0));

                float c = (half == 0) ? mhc_sinkhorn_init_1tok(v0, sq0, p2_lane, t0, valid0, H, a) : 0.f;

                uint8_t* sf_tok_row = smem.p2.sf[tok_local];
                uint8_t* sf_half_ptr = &sf_tok_row[iter_base * 8 + (p2_lane >> 2)];
                const auto* u_row = u_grp + int64_t(row0) * H + iter_base * 256 + h_lane;
                auto* y_row = StoreBF16 ? (y_base + int64_t(valid0 ? t0 : (tokens - 1)) * H + iter_base * 256 + h_lane) : nullptr;
                uint8_t* fp4_row = StoreFP4 ? (y_fp4_base + int64_t(valid0 ? t0 : (tokens - 1)) * (H / 2) + iter_base * 128 + (h_lane >> 1)) : nullptr;
                uint4 in0 = __ldbl(reinterpret_cast<const uint4*>(u_row + 0 * 256));
                uint4 in1 = __ldbl(reinterpret_cast<const uint4*>(u_row + 1 * 256));
                uint4 in2 = __ldbl(reinterpret_cast<const uint4*>(u_row + 2 * 256));
                uint4 in3 = __ldbl(reinterpret_cast<const uint4*>(u_row + 3 * 256));
                float4 w0_p = *reinterpret_cast<const float4*>(w_ptr + iter_base * 256 + p2_lane * 4);
                float4 w1_p = *reinterpret_cast<const float4*>(w_ptr + iter_base * 256 + p2_lane * 4 + 128);
                uint32_t token_amax_u = 0u;

                #pragma unroll
                for (int k = 0; k < 10; ++k) {
                    const float4 w0 = w0_p, w1 = w1_p;
                    const uint4 input = ((k & 3) == 0) ? in0 : (((k & 3) == 1) ? in1 : (((k & 3) == 2) ? in2 : in3));
                    if (half == 0) {
                        if (k > 0) {
                            c = mhc_sinkhorn_row_norm(c, sink_eps);
                        }
                        {
                            c = mhc_sinkhorn_col_norm(c, sink_eps);
                        }
                    }
                    const uint4 output = mhc_rmsnorm_vec8(input, norm_inv0, w0, w1);
                    if constexpr (StoreBF16) {
                        if (valid0) tix::st_global_wt_v4(y_row + k * 256, output);
                    }
                    if (k + 1 < 10) {
                        const int w_base = (iter_base + k + 1) * 256 + p2_lane * 4;
                        w0_p = *reinterpret_cast<const float4*>(w_ptr + w_base);
                        w1_p = *reinterpret_cast<const float4*>(w_ptr + w_base + 128);
                    }
                    if (k + 4 < 10) {
                        uint4 nxt_in = __ldbl(reinterpret_cast<const uint4*>(u_row + (k + 4) * 256));
                        if ((k & 3) == 0) in0 = nxt_in;
                        else if ((k & 3) == 1) in1 = nxt_in;
                        else if ((k & 3) == 2) in2 = nxt_in;
                        else in3 = nxt_in;
                    }
                    if constexpr (NeedSecondPass) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        token_amax_u = max(token_amax_u, local_amax);
                        if constexpr (StoreFP4) {
                            const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                            if ((p2_lane & 3) == 0) sf_half_ptr[k * 8] = static_cast<uint8_t>(biased_exp);
                        }
                        if (k < RegVectors) token_values[k] = output;
                        else p2_extra[k - RegVectors][p2_tid] = output;
                    } else if constexpr (StoreFP4) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                        if ((p2_lane & 3) == 0) sf_half_ptr[k * 8] = static_cast<uint8_t>(biased_exp);
                        if (valid0) {
                            write_fp8_fp4_vec(biased_exp, nullptr, fp4_row + k * 128, output, 0.f);
                        }
                    }
                    if (half == 0) {
                        {
                            c = mhc_sinkhorn_row_norm(c, sink_eps);
                        }
                        {
                            c = mhc_sinkhorn_col_norm(c, sink_eps);
                        }
                    }
                }
                if (half == 0 && p2_lane < 16 && valid0) a.new_comb[int64_t(t0) * 16 + p2_lane] = c;
                if constexpr (StoreFP4) {
                    if (valid0) {
                        __syncwarp();
                        if (p2_lane < 20) {
                            uint32_t* sf_dst = a.y_fp4_sf + int64_t(t0) * (H / 128) + half * 20;
                            const uint32_t sf_word = *reinterpret_cast<const uint32_t*>(sf_tok_row + (half * 20 + p2_lane) * 4);
                            tix::st_global_cs_u32(sf_dst + p2_lane, sf_word);
                        }
                    }
                }
                if constexpr (NeedSecondPass) {
                    #pragma unroll
                    for (int shift = 1; shift < 32; shift <<= 1) {
                        token_amax_u = max(token_amax_u, __shfl_xor_sync(0xffffffff, token_amax_u, shift));
                    }
                    if (p2_lane == 0) smem.p2.amax[tok_local][half] = token_amax_u;
                    __ppu_barrier_sync_defer(0, 256, 1);
                    if (valid0) {
                        const uint32_t full_amax_u = max(smem.p2.amax[tok_local][0], smem.p2.amax[tok_local][1]);
                        float scale, inv_s;
                        compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(static_cast<uint16_t>(full_amax_u))), scale, inv_s);
                        if (half == 0 && p2_lane == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t0) * a.sf_stride_token] = scale;
                        uint8_t* fp8_dst = StoreFP8 ? (y_fp8_base + int64_t(t0) * H + iter_base * 256 + h_lane) : nullptr;
                        uint8_t* fp4_dst = StoreFP4 ? (y_fp4_base + int64_t(t0) * (H / 2) + iter_base * 128 + (h_lane >> 1)) : nullptr;
                        uint32_t cur_be = 0u;
                        if constexpr (StoreFP4) cur_be = sf_half_ptr[0];
                        #pragma unroll
                        for (int k = 0; k < RegVectors; ++k) {
                            uint32_t nxt_be = 0u;
                            if constexpr (StoreFP4) nxt_be = sf_half_ptr[(k + 1) * 8];
                            write_fp8_fp4_vec(cur_be,
                                              StoreFP8 ? (fp8_dst + k * 256) : nullptr,
                                              StoreFP4 ? (fp4_dst + k * 128) : nullptr, token_values[k], inv_s);
                            cur_be = nxt_be;
                        }
                        uint4 cur_v = p2_extra[0][p2_tid];
                        #pragma unroll
                        for (int k = RegVectors; k < 10; ++k) {
                            uint4 nxt_v = cur_v;
                            uint32_t nxt_be = cur_be;
                            if (k + 1 < 10) {
                                nxt_v = p2_extra[k + 1 - RegVectors][p2_tid];
                                if constexpr (StoreFP4) nxt_be = sf_half_ptr[(k + 1) * 8];
                            }
                            write_fp8_fp4_vec(cur_be,
                                              StoreFP8 ? (fp8_dst + k * 256) : nullptr,
                                              StoreFP4 ? (fp4_dst + k * 128) : nullptr, cur_v, inv_s);
                            cur_v = nxt_v; cur_be = nxt_be;
                        }
                    }
                }
            }

            unsigned long long b2_tgt = 0ULL;
            const bool need_b2 = !IsOneWave && (wave_idx + 1 < loop_waves);
            if (need_b2) {
                __ppu_barrier_sync_defer(0, 256, 1);
                if (p2_tid == 0) {
                    auto* ptr = reinterpret_cast<unsigned long long*>(a.counters) + group_id;
                    const unsigned long long prev = atomicAdd(ptr, 1ULL);
                    b2_tgt = (prev / static_cast<unsigned long long>(S) + 1ULL) * static_cast<unsigned long long>(S);
                    if (prev + 1ULL == b2_tgt) b2_tgt = 0ULL;
                }
            }
            if constexpr (NeedSecondPass) {
                if (has_prev) {
                    uint32_t cur_be = 0u;
                    if constexpr (StoreFP4) cur_be = sf_ptr[0];
                    #pragma unroll
                    for (int iter = 0; iter < RegVectors; ++iter) {
                        uint32_t nxt_be = 0u;
                        if constexpr (StoreFP4) nxt_be = sf_ptr[(iter + 1) * 8];
                        write_fp8_fp4_vec(cur_be, prev_fp8_dst + iter * 256,
                                          StoreFP4 ? (prev_fp4_dst + iter * 128) : nullptr,
                                          token_values[iter], prev_inv);
                        cur_be = nxt_be;
                    }
                    uint4 cur_v = p2_extra[0][p2_tid];
                    #pragma unroll
                    for (int iter = RegVectors; iter < Iters; ++iter) {
                        uint4 nxt_v = cur_v;
                        uint32_t nxt_be = cur_be;
                        if (iter + 1 < Iters) {
                            nxt_v = p2_extra[iter + 1 - RegVectors][p2_tid];
                            if constexpr (StoreFP4) nxt_be = sf_ptr[(iter + 1) * 8];
                        }
                        write_fp8_fp4_vec(cur_be, prev_fp8_dst + iter * 256,
                                          StoreFP4 ? (prev_fp4_dst + iter * 128) : nullptr,
                                          cur_v, prev_inv);
                        cur_v = nxt_v; cur_be = nxt_be;
                    }
                }
            }
            if (need_b2) {
                if (p2_tid == 0 && b2_tgt != 0ULL) {
                    const volatile unsigned long long* vptr =
                        reinterpret_cast<const volatile unsigned long long*>(a.counters) + group_id;
                    #pragma unroll 1
                    while (*vptr < b2_tgt) { __nanosleep(2); }
                }
                __ppu_barrier_sync_defer(0, 256, 0);
            }
        } // end Phase 2
    } // end mb
#endif
}

}

#endif // DG_MHC_ARGS_ONLY
