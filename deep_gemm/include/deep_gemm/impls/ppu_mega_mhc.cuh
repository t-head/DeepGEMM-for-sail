#pragma once
#include <type_traits>
#include <hggc_runtime.h>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <cstdint>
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
};
}

#ifndef DG_MHC_ARGS_ONLY
#include <cutlass/cutlass.h>
#include <cute/arch/copy_ppu.hpp>
#include <cute/arch/copy_ppu0015_aiu.hpp>
#include <cute/arch/mma_ppu0015.hpp>
#include <cute/arch/util.hpp>

namespace deep_gemm::mhc::primitives {

CUTLASS_DEVICE void cp_async_16(void* dst, const void* src, const bool pred) {
#if defined(__HGGC_ARCH__)
    const uint32_t dst_addr = cute::cast_smem_ptr_to_uint(dst);
    const uint32_t src_size = pred ? 16 : 0;
    asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::
                 "r"(dst_addr), "l"(src), "r"(src_size));
#endif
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

} // namespace tc02
#endif

} // namespace deep_gemm::mhc::primitives

namespace deep_gemm::mhc {
// Partials: [tile, split, 64 tokens, 24 projections + residual square sum + pre-mix square sum].
// Keep BF16 rounding boundaries and route, TF32 and Split-K accumulation order.
constexpr int M = 64, P = 26;

// Monotonic 64-bit phase barrier:
// - Counters advance by S per launch with no exit barrier or counter reset.
// - Volatile polling avoids cache invalidation on every spin iteration and
//   prevents spin-loop elision.
// - A single GPU-scope fence after spin exit acquires cross-CU visibility.
template<int S>
__device__ __forceinline__ uint64_t phase_barrier_arrive_u64(int* counters, int tid, int flag_idx) {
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

template<int H, bool StoreBF16, bool StoreFP8, int SFBlockM, int Parts=1, bool PerTokenFP8=false, bool StreamingOut=false>
__device__ __forceinline__ uint32_t store_norm(Args a, const uint4* values, int token, int hidden,
                                              __ppu_bfloat16* bf16_dst, bool valid) {
    if constexpr(StoreBF16) if(valid) {
        #pragma unroll
        for(int part=0;part<Parts;++part) {
            if constexpr(StreamingOut) {
                if (a.tokens >= 3200) {
                    const uint4 v = values[part];
                    asm volatile("ppu.st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                        :: "l"(bf16_dst + part * 128), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
                } else {
                    *reinterpret_cast<uint4*>(bf16_dst+part*128)=values[part];
                }
            } else {
                *reinterpret_cast<uint4*>(bf16_dst+part*128)=values[part];
            }
        }
    }
    if constexpr(PerTokenFP8) {
        uint32_t maximum=0;
        #pragma unroll
        for(int part=0;part<Parts;++part) {
            const auto* words=reinterpret_cast<const uint32_t*>(values+part);
            maximum=__vmaxu2(maximum,__vmaxu2(__vmaxu2(words[0]&0x7fff7fffu,words[1]&0x7fff7fffu),
                                                        __vmaxu2(words[2]&0x7fff7fffu,words[3]&0x7fff7fffu)));
        }
        return max(maximum&0xffffu,maximum>>16);
    } else if constexpr(StoreFP8) {
        uint32_t amax[Parts],exponent[Parts],converted[Parts][Parts==2 ? 2 : 4];
        __ppu_bfloat162 inverse[Parts];
        #pragma unroll
        for(int part=0;part<Parts;++part) {
            const auto* words=reinterpret_cast<const uint32_t*>(values+part);
            const uint32_t maximum=__vmaxu2(__vmaxu2(words[0]&0x7fff7fffu,words[1]&0x7fff7fffu),
                                           __vmaxu2(words[2]&0x7fff7fffu,words[3]&0x7fff7fffu));
            amax[part]=max(maximum&0xffffu,maximum>>16);
        }
        #pragma unroll
        for(int shift=1;shift<=2;shift*=2) {
            #pragma unroll
            for(int part=0;part<Parts;++part)
                amax[part]=max(amax[part],__shfl_xor_sync(0xffffffff,amax[part],shift));
        }
        #pragma unroll
        for(int part=0;part<Parts;++part) {
            exponent[part]=max((amax[part]+31u)>>7,113u)-8u;
            inverse[part]=__bfloat162bfloat162(__ushort_as_bfloat16((254u-exponent[part])<<7));
        }
        if constexpr(Parts==2) {
            #pragma unroll
            for(int i=0;i<2;++i) {
                #pragma unroll
                for(int part=0;part<Parts;++part) {
                    const auto* pairs=reinterpret_cast<const __ppu_bfloat162*>(values+part);
                    const float2 lo=__bfloat1622float2(__hmul2(pairs[i*2],inverse[part]));
                    const float2 hi=__bfloat1622float2(__hmul2(pairs[i*2+1],inverse[part]));
                    converted[part][i]=__hg_fp8x4_e4m3(make_float4(lo.x,lo.y,hi.x,hi.y)).__x;
                }
            }
        } else {
            #pragma unroll
            for(int i=0;i<4;++i) {
                #pragma unroll
                for(int part=0;part<Parts;++part) {
                    const auto* pairs=reinterpret_cast<const __ppu_bfloat162*>(values+part);
                    const float2 scaled=__bfloat1622float2(__hmul2(pairs[i],inverse[part]));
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
                        asm volatile("ppu.st.global.wt.v2.u32 [%0], {%1,%2};"
                            :: "l"(a.y_fp8+int64_t(token)*H+hidden+part*128), "r"(packed.x), "r"(packed.y));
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

template<int H, int Lanes, bool StreamingOut=false, class Load>
__device__ __forceinline__ void store_token_fp8(Args a, Load load,
                                               uint32_t maximum, int token, bool valid) {
    #pragma unroll
    for(int shift=1;shift<Lanes;shift*=2)
        maximum=max(maximum,__shfl_xor_sync(0xffffffff,maximum,shift,Lanes));
    const float clamped=fmaxf(__bfloat162float(__ushort_as_bfloat16(maximum)),1e-4f);
    // Keep separate FP32 rounding for scale and inverse.
    const float scale=clamped*(1.f/448.f);
    const float inverse=(1.f/clamped)*448.f;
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
                    const float2 lo=__bfloat1622float2(pairs[i*2]);
                    const float2 hi=__bfloat1622float2(pairs[i*2+1]);
                    reinterpret_cast<uint32_t*>(&packed)[i]=__hg_fp8x4_e4m3(
                        make_float4(lo.x*inverse,lo.y*inverse,hi.x*inverse,hi.y*inverse)).__x;
                }
                if constexpr(StreamingOut) {
                    asm volatile("ppu.st.global.wt.v2.u32 [%0], {%1,%2};"
                        :: "l"(dst+(group*4+part)*Lanes*8), "r"(packed.x), "r"(packed.y));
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
            const float2 v=__bfloat1622float2(pairs[i]);
            values[2*i]=fmaf(v.x,weights[route],values[2*i]);
            values[2*i+1]=fmaf(v.y,weights[route],values[2*i+1]);
        }
    }
    uint4 packed;
    #pragma unroll
    for(int i=0;i<4;++i) {
        const auto rounded=__floats2bfloat162_rn(values[2*i],values[2*i+1]);
        reinterpret_cast<__ppu_bfloat162*>(&packed)[i]=rounded;
        const float2 v=__bfloat1622float2(rounded);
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
         bool Shifted=true, int Warps=4, bool LocalCompletion=false, bool Contiguous=false>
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
                    const float2 u=__bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(uv)[z/2]);
                    const float2 w=__bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(wv)[z/2]);
                    const float w0=w.x*a.norm_scale,w1=w.y*a.norm_scale;
                    reinterpret_cast<__ppu_bfloat162*>(&output)[z/2]=__floats2bfloat162_rn((u.x*interleaved_inv)*w0,(u.y*interleaved_inv)*w1);
                }
                normalize_columns();
                #pragma unroll
                for(int z=4;z<8;z+=2) {
                    const float2 u=__bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(uv)[z/2]);
                    const float2 w=__bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(wv)[z/2]);
                    const float w0=w.x*a.norm_scale,w1=w.y*a.norm_scale;
                    reinterpret_cast<__ppu_bfloat162*>(&output)[z/2]=__floats2bfloat162_rn((u.x*interleaved_inv)*w0,(u.y*interleaved_inv)*w1);
                }
                token_amax=max(token_amax,store_norm<H,StoreBF16,StoreFP8,SFBlockM,1,PerTokenFP8>(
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
                            const float2 u=__bfloat1622float2(uv[z]);
                            const float2 w=__bfloat1622float2(wv[z]);
                            const float w0=UnitScale ? w.x : w.x*a.norm_scale;
                            const float w1=UnitScale ? w.y : w.y*a.norm_scale;
                            reinterpret_cast<__ppu_bfloat162*>(&output)[z]=__floats2bfloat162_rn((u.x*inv)*w0,(u.y*inv)*w1);
                        }
                        token_amax=max(token_amax,store_norm<H,StoreBF16,StoreFP8,SFBlockM,1,PerTokenFP8>(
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
            if constexpr(!Shifted && H==7168 && StoreBF16 && !StoreFP8) {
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
                        const float2 u=__bfloat1622float2(uv[z]);
                        const float2 w=__bfloat1622float2(wv[z]);
                        const float w0=UnitScale ? w.x : w.x*a.norm_scale;
                        const float w1=UnitScale ? w.y : w.y*a.norm_scale;
                        reinterpret_cast<__ppu_bfloat162*>(&output)[z]=__floats2bfloat162_rn((u.x*inv)*w0,(u.y*inv)*w1);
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
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=true, int TaskSplits=1>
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
                const float2 u = __bfloat1622float2(uv[z]);
                const float2 w = __bfloat1622float2(wv[z]);
                reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                    __floats2bfloat162_rn(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                          __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
            }
            sum = c + __shfl_xor_sync(0xffffffff, c, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
            c = c * __ppu_rcpf(sum + a.sink_eps);
            #pragma unroll
            for (int z = 2; z < 4; ++z) {
                const float2 u = __bfloat1622float2(uv[z]);
                const float2 w = __bfloat1622float2(wv[z]);
                reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                    __floats2bfloat162_rn(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                          __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
            }
            token_amax = max(token_amax, store_norm<H, StoreBF16, StoreFP8, SFBlockM, 1, PerTokenFP8, false>(
                a, &output, t, h, y_row + h, valid));
            if constexpr (PerTokenFP8) storage.buf[iter][tid] = output;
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
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=true, bool CompactK=false, bool UsePhaseBarrier=false>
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
                    const float2 u = __bfloat1622float2(uv[z]);
                    const float2 w = __bfloat1622float2(wv[z]);
                    reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                        __floats2bfloat162_rn(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                              __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
                }
                if constexpr (PerTokenFP8) {
                    const auto* words = reinterpret_cast<const uint32_t*>(&output);
                    const uint32_t m = __vmaxu2(__vmaxu2(words[0] & 0x7fff7fffu, words[1] & 0x7fff7fffu),
                                                __vmaxu2(words[2] & 0x7fff7fffu, words[3] & 0x7fff7fffu));
                    token_amax = max(token_amax, max(m & 0xffffu, m >> 16));
                    norm_out[pack] = output;
                } else if constexpr (StoreBF16 && !StoreFP8) {
                    *reinterpret_cast<uint4*>(y_row + h) = output;
                } else {
                    token_amax = max(token_amax, store_norm<H, StoreBF16, StoreFP8, SFBlockM, 1, PerTokenFP8>(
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
                const float clamped = fmaxf(__bfloat162float(__ushort_as_bfloat16(token_amax)), 1e-4f);
                const float scale = clamped * (1.f / 448.f);
                const float fp8_inv = (1.f / clamped) * 448.f;
                if (tid == 0)
                    reinterpret_cast<float*>(a.primary_sf)[int64_t(t) * a.sf_stride_token] = scale;
                uint8_t* dst = a.y_fp8 + int64_t(t) * H + tid * 8;
                #pragma unroll
                for (int pack = 0; pack < Packs; ++pack) {
                    const uint4 in = norm_out[pack];
                    if constexpr (StoreBF16)
                        *reinterpret_cast<uint4*>(y_row + pack * (Threads * 8) + tid * 8) = in;
                    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&in);
                    uint2 packed;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float2 lo = __bfloat1622float2(pairs[i * 2]);
                        const float2 hi = __bfloat1622float2(pairs[i * 2 + 1]);
                        reinterpret_cast<uint32_t*>(&packed)[i] = __hg_fp8x4_e4m3(
                            make_float4(lo.x * fp8_inv, lo.y * fp8_inv, hi.x * fp8_inv, hi.y * fp8_inv)).__x;
                    }
                    *reinterpret_cast<uint2*>(dst + pack * (Threads * 8)) = packed;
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
                        const float2 u = __bfloat1622float2(uv[z]);
                        const float2 w = __bfloat1622float2(wv[z]);
                        reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                            __floats2bfloat162_rn(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                                  __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
                    }
                    token_amax = max(token_amax, store_norm<H, StoreBF16, StoreFP8, SFBlockM, 1, PerTokenFP8>(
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
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=false, bool Shifted=true, int TaskSplits=2, bool CompactK=false, bool PerGroupBarrier=false, bool UsePhaseBarrier=false>
__device__ __forceinline__ void single_ring_finish(Args a, void* scratch, uint32_t producer_task, uint64_t phase_target=0) {
    if constexpr (Shifted && LocalCompletion && TileM == 32 && TaskSplits == 1 && S >= 24) {
        single_ring_finish_shifted_decoupled<H, S, Iters, TailRows, StoreBF16, StoreFP8, SFBlockM, PerTokenFP8, CompactK, UsePhaseBarrier>(
            a, scratch, producer_task, phase_target);
        return;
    } else if constexpr (Shifted && LocalCompletion && S / TaskSplits >= 16) {
        single_ring_finish_shifted_token<H, S, Iters, TileM, TailRows, StoreBF16, StoreFP8, SFBlockM, PerTokenFP8, TaskSplits>(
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
    auto* padding=reinterpret_cast<__ppu_bfloat16*>(a.partials+((tokens+63)/64)*S*64*P);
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
                for(int z=0;z<8;++z) scaled[z]=__bfloat162float(raw[z])*a.norm_scale;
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
    if constexpr(!Shifted && H==4096 && Threads==64 && StoreBF16 && !StoreFP8 &&
                 LocalCompletion && (2*S/TaskSplits)>=12 && (2*S/TaskSplits)<=22) {
        const int group=producer_task/S;
        const int first_row=group%2*TileM;
        finish_normal_bf16<S,Iters,true,false,TaskSplits>(
            a,group/2,reinterpret_cast<__ppu_bfloat16*>(scratch),
            first_row+2*(producer_task%S)/TaskSplits,first_row+TileM);
        return;
    }
    if constexpr(!Shifted && Threads==64 && StoreBF16 && !StoreFP8 && !LocalCompletion) {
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
            if constexpr(H==4096 && Threads==64 && StoreBF16 && !StoreFP8 && !CompactK && LocalCompletion && S<=22) {
                finish_normal_bf16<S,Iters,true,false,TaskSplits>(
                    a,token/M,reinterpret_cast<__ppu_bfloat16*>(scratch),row,row+Rows);
            } else {
                finish<H,S,Iters,false,StoreBF16,StoreFP8,SFBlockM,PerTokenFP8,false,Threads/32,LocalCompletion>(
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
                        const float u0=__bfloat162float(uv[z]),u1=__bfloat162float(uv[z+1]);
                        reinterpret_cast<__ppu_bfloat162*>(&output)[z/2]=
                            __floats2bfloat162_rn((u0*inverse)*scaled[z],(u1*inverse)*scaled[z+1]);
                    }
                    return output;
                };
                if constexpr(StoreFP8) {
                    uint4 normalized[2];
                    #pragma unroll
                    for(int part=0;part<2;++part) normalized[part]=normalize(part);
                    const bool row_valid=!TailRows || t<tokens;
                    token_amax=max(token_amax,store_norm<H,StoreBF16,true,SFBlockM,2,PerTokenFP8,!LocalCompletion>(
                        output_args,normalized,0,h_lane,y_row+h,row_valid));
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
                        store_norm<H,StoreBF16,false,SFBlockM,1,false,!LocalCompletion>(a,&output,t,h+part*128,
                            y_row+h+part*128,true);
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
// for lossless BF16 MMA projection.
template<int H>
__device__ __forceinline__ void ppu_mega_mhc_fn_bf16_device(Args a) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    constexpr int TotalElems = 24 * 4 * H;
    constexpr int TotalVec4 = TotalElems / 4;
    const int stride = int(gridDim.x) * int(blockDim.x);
    __ppu_bfloat16* fn_lo = a.fn_bf16 + TotalElems;
    for (int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); idx < TotalVec4; idx += stride) {
        const float4 fv = *reinterpret_cast<const float4*>(a.fn + idx * 4);
        uint2 hi2, lo2;
        auto* ph = reinterpret_cast<__ppu_bfloat162*>(&hi2);
        auto* pl = reinterpret_cast<__ppu_bfloat162*>(&lo2);
        ph[0] = __floats2bfloat162_rn(fv.x, fv.y);
        ph[1] = __floats2bfloat162_rn(fv.z, fv.w);
        const float2 fh0 = __bfloat1622float2(ph[0]);
        const float2 fh1 = __bfloat1622float2(ph[1]);
        pl[0] = __floats2bfloat162_rn(fv.x - fh0.x, fv.y - fh0.y);
        pl[1] = __floats2bfloat162_rn(fv.z - fh1.x, fv.w - fh1.y);
        *reinterpret_cast<uint2*>(a.fn_bf16 + idx * 4) = hi2;
        *reinterpret_cast<uint2*>(fn_lo + idx * 4) = lo2;
    }
#endif
}

// Low-latency decode kernel for shifted Mega-mHC (H=5120, Iters=20, TileM=32, KWarps=5, S=32).
// 320 threads (10 warps) reduce 5x32 K-slices in SMEM before a 64-bit monotonic phase barrier,
// then execute fused Norm (warps 0..3) || Mix (warps 4..7) in parallel using named bar.sync.
template<int H, int S, int TileM, int KWarps, bool TailRows=false,
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=true>
__device__ __forceinline__ void ppu_mega_mhc_decode_device(Args a) {
    static_assert(H == 5120 && S == 32 && TileM == 32 && KWarps == 5,
                  "ppu_mega_mhc_decode_device expects H=5120, S=32, TileM=32, KWarps=5");
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    constexpr int Iters = 20;
    constexpr int MWarps = TileM / 16;          // 2
    constexpr int Warps = MWarps * KWarps;      // 10
    constexpr int Threads = Warps * 32;         // 320
    constexpr int KSub = 32;
    constexpr int K = KSub * KWarps;            // 160 (= H / S, one tile per split)
    constexpr int BCubeStride = 24 * 32;
    constexpr int ASwizzle = 1;
    constexpr int DecPStride = 32;
    constexpr int DecRowStride = S * DecPStride;

    struct __align__(1024) DecodeStorage {
        float weights[KWarps][2][BCubeStride];
        __ppu_bfloat16 inputs[KWarps][4][TileM * KSub];
    };
    static_assert(sizeof(float) * KWarps * TileM * 26 <= sizeof(DecodeStorage),
                  "DecodeStorage must cover KWarps partial reduction");
    __shared__ __align__(1024) DecodeStorage storage;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mw = warp % MWarps;
    const int kw = warp / MWarps;
    const int tokens = a.tokens;
    const int mb = int(blockIdx.x);
    const int split = int(blockIdx.y);
    const int64_t tokens_pad = int64_t((tokens + 63) / 64) * 64;
    auto* padding = reinterpret_cast<__ppu_bfloat16*>(a.partials + tokens_pad * S * (DecPStride + 1));

    auto load_b = [&](float* dest, int k_col) {
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b32"
            "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
            :: "r"((void*)dest), "l"(a.fn),
            "r"(4 * H), "r"(24), "r"(1), "r"(32), "r"(24), "r"(1),
            "l"((uint64_t)(4 * H * 4)), "l"((uint64_t)(32 * 4)),
            "r"(k_col), "r"(0), "r"(0), "r"(0));
    };

    const int k_base = split * K + kw * KSub;
    // Split fences so Mix starts as soon as inputs arrive while cold a.fn weights stay in flight.
    if (mw == 0 && lane == 0) {
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b16"
            "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
            :: "r"((void*)storage.inputs[kw][0]), "l"(a.residual),
            "r"(H), "r"(tokens), "r"(4), "r"(KSub), "r"(TileM), "r"(4),
            "l"((uint64_t)(4 * H * 2)), "l"((uint64_t)(H * 2)),
            "r"(k_base), "r"(mb * TileM), "r"(0), "r"(ASwizzle));
    }
    cute::cp_async_fence();
    if (mw == 0 && lane == 0) load_b(storage.weights[kw][0], k_base);
    if (mw == 1 && lane == 0) load_b(storage.weights[kw][1], H + k_base);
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
        asm volatile("bar.sync %0, 64;" :: "r"(kw + 1) : "memory");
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
    if (mw == 0) cute::cp_async_wait<1>();
    kw_sync();

    float acc[12] = {};
    float sq[2] = {}, usq[2] = {};
    uint4 delayed_u;
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int row = mw * 16 + part * 8 + (lane >> 2);
        const int off = row * KSub + (k_off ^ (((row >> 1) & 3) * 8));
        const uint4 x_cur = x_preload[part];
        const float* pre_f = reinterpret_cast<const float*>(&res_pre[part]);
        const float* post_f = reinterpret_cast<const float*>(&res_post[part]);
        const float* comb_f = reinterpret_cast<const float*>(res_comb[part]);

        uint4 old_v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            old_v[j] = *reinterpret_cast<const uint4*>(storage.inputs[kw][j] + off);
        asm volatile("" ::: "memory");

        uint4 packed_r[4];
        #pragma unroll
        for (int z = 0; z < 8; z += 2) {
            float old[5][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(&old_v[j])[z >> 1]);
                old[j][0] = f2.x; old[j][1] = f2.y;
            }
            {
                const float2 f2 = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(&x_cur)[z >> 1]);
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
                reinterpret_cast<__ppu_bfloat162*>(&packed_r[route])[z >> 1] = __floats2bfloat162_rn(v0, v1);
            }
        }

        __ppu_bfloat16* res_out = res_row_base[part] + k_base + k_off;
        float u[8] = {};
        #pragma unroll
        for (int route = 0; route < 4; ++route) {
            const float pre = pre_f[route];
            #pragma unroll
            for (int z = 0; z < 8; z += 2) {
                const float2 v = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(&packed_r[route])[z >> 1]);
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
                static_cast<uint32_t>(__cvta_generic_to_shared(storage.inputs[kw][route] + off)),
                &matrix_packed);
            asm volatile("ppu.st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                :: "l"(res_out + route * H), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        }

        uint4 packed_u;
        #pragma unroll
        for (int z = 0; z < 8; z += 2)
            reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z >> 1] = __floats2bfloat162_rn(u[z], u[z + 1]);
        if (part == 1) {
            delayed_u = packed_u;
        } else {
            #pragma unroll
            for (int z = 0; z < 8; z += 2) {
                const float2 v = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(&packed_u)[z >> 1]);
                usq[0] = fmaf(v.x, v.x, usq[0]);
                usq[0] = fmaf(v.y, v.y, usq[0]);
            }
            *reinterpret_cast<uint4*>(y_row_base[0] + k_base + k_off) = packed_u;
        }
    }
    cute::cp_async_wait<0>();
    kw_sync();

    uint32_t next_route_a[8];
    const int row_in_half = mw * 16;
    #pragma unroll
    for (int route = 0; route < 4; ++route) {
        if (route == 3) {
            if (mw == 0) cute::cp_async_wait<0>();
            kw_sync();
        }
        uint32_t b_packet[2][12];
        #pragma unroll
        for (int packet = 0; packet < 2; ++packet)
            manual_lifetime_load_n24<BCubeStride>(b_packet[packet], storage.weights[kw][route & 1], packet * 2);

        if (route < 2) {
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
                    packed, storage.inputs[kw][route], packet * 8, row_in_half);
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
                    next_route_a + packet * 4, storage.inputs[kw][3], packet * 8, row_in_half);
        }

        #pragma unroll
        for (int packet = 0; packet < 2; ++packet)
            manual_lifetime_drain_n24(acc, reinterpret_cast<const uint32_t*>(r + packet * 8), b_packet[packet]);

        if (route < 2) {
            if (mw == 0 && route == 1) cute::cp_async_wait<1>();
            kw_sync();
        }
        if (route == 2) {
            #pragma unroll
            for (int z = 0; z < 8; z += 2) {
                const float2 v = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(&delayed_u)[z >> 1]);
                usq[1] = fmaf(v.x, v.x, usq[1]);
                usq[1] = fmaf(v.y, v.y, usq[1]);
            }
            *reinterpret_cast<uint4*>(y_row_base[1] + k_base + k_off) = delayed_u;
        }
    }

    // Reduce the 5 K-warps in SMEM, then write 128B-aligned [t][split][32] Mix and [t][split] Norm partials.
    float* p = a.partials + (int64_t(mb) * TileM * S + split) * DecPStride;
    float* p_usq = a.partials + tokens_pad * S * DecPStride;
    __syncthreads();
    auto* kw_red = reinterpret_cast<float(*)[TileM][26]>(&storage);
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
    constexpr int TotalCols = TileM * 26;
    for (int idx = tid; idx < TotalCols; idx += Threads) {
        const int row = idx / 26;
        const int col = idx % 26;
        float sum = kw_red[0][row][col];
        #pragma unroll
        for (int k_i = 1; k_i < KWarps; ++k_i) sum += kw_red[k_i][row][col];
        if (col < 25) p[row * DecRowStride + col] = sum;
        else {
            const int t = mb * TileM + row;
            if (!TailRows || t < tokens) p_usq[int64_t(t) * S + split] = sum;
        }
    }

    const uint64_t phase_target = phase_barrier_arrive_u64<S>(a.counters, tid, mb);

    // Fused epilogue: 1 token per CTA (warps 0..3 Norm, warps 4..7 Mix).
    constexpr int NormWarps = 4;
    constexpr int MixWarps = 4;
    constexpr int Packs = 5; // 5120 / (128 * 8)
    struct __align__(1024) FusedFinishStorage {
        __ppu_bfloat16 weight[H];       // 10,240 B
        uint4 buf[Packs][128];          // 10,240 B
        float warp_sum;
        uint32_t warp_amax[NormWarps];
        float mix_smem[MixWarps][32];
    };
    static_assert(sizeof(FusedFinishStorage) <= sizeof(DecodeStorage),
                  "FusedFinishStorage exceeds DecodeStorage");
    auto& fst = *reinterpret_cast<FusedFinishStorage*>(&storage);

    const bool is_norm = (warp < NormWarps);
    const bool is_mix = (warp >= NormWarps && warp < NormWarps + MixWarps);
    if (is_norm) {
        for (int pos = tid * 8; pos < H; pos += 128 * 8)
            primitives::cp_async_16(fst.weight + pos, a.weight + pos, true);
        cute::cp_async_fence();
    }

    phase_barrier_wait_u64(a.counters, tid, mb, phase_target);

    if (is_norm) {
        const int norm_t = mb * TileM + split;
        const bool norm_valid = !TailRows || norm_t < tokens;
        const int safe_t = norm_valid ? norm_t : (tokens - 1);
        auto* norm_y_row = a.y + int64_t(safe_t) * H;
        #pragma unroll
        for (int pack = 0; pack < 2; ++pack)
            primitives::cp_async_16(&fst.buf[pack][tid], norm_y_row + pack * 1024 + tid * 8, norm_valid);
        cute::cp_async_fence();
        #pragma unroll
        for (int pack = 2; pack < Packs; ++pack)
            primitives::cp_async_16(&fst.buf[pack][tid], norm_y_row + pack * 1024 + tid * 8, norm_valid);
        cute::cp_async_fence();

        float usq_local = 0.f;
        if (tid < S / 4) {
            const float4 v4 = *reinterpret_cast<const float4*>(
                const_cast<const float*>(p_usq + int64_t(safe_t) * S + tid * 4));
            usq_local = (v4.x + v4.y) + (v4.z + v4.w);
        }
        #pragma unroll
        for (int shift = (S / 4) / 2; shift >= 1; shift >>= 1)
            usq_local += __shfl_xor_sync(0xffffffff, usq_local, shift);
        if (tid == 0) fst.warp_sum = usq_local;
        cute::cp_async_wait<1>();
        asm volatile("bar.sync 1, 128;" ::: "memory");

        float inverse = rsqrtf(fmaf(fst.warp_sum, 1.f / float(H), a.norm_eps));
        asm volatile("" : "+f"(inverse));
        const float norm_scale = a.norm_scale;
        uint32_t token_amax = 0;
        uint4 norm_out[PerTokenFP8 ? Packs : 1];
        #pragma unroll
        for (int pack = 0; pack < Packs; ++pack) {
            if (pack == 2) cute::cp_async_wait<0>();
            const int h = pack * 1024 + tid * 8;
            const uint4 u_vec = fst.buf[pack][tid];
            const uint4 w_vec = *reinterpret_cast<const uint4*>(fst.weight + h);
            const auto* uv = reinterpret_cast<const __ppu_bfloat162*>(&u_vec);
            const auto* wv = reinterpret_cast<const __ppu_bfloat162*>(&w_vec);
            uint4 output;
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                const float2 u = __bfloat1622float2(uv[z]);
                const float2 w = __bfloat1622float2(wv[z]);
                reinterpret_cast<__ppu_bfloat162*>(&output)[z] =
                    __floats2bfloat162_rn(__fmul_rn(__fmul_rn(u.x, inverse), __fmul_rn(w.x, norm_scale)),
                                          __fmul_rn(__fmul_rn(u.y, inverse), __fmul_rn(w.y, norm_scale)));
            }
            if constexpr (PerTokenFP8) {
                const auto* words = reinterpret_cast<const uint32_t*>(&output);
                const uint32_t m = __vmaxu2(__vmaxu2(words[0] & 0x7fff7fffu, words[1] & 0x7fff7fffu),
                                            __vmaxu2(words[2] & 0x7fff7fffu, words[3] & 0x7fff7fffu));
                token_amax = max(token_amax, max(m & 0xffffu, m >> 16));
                norm_out[pack] = output;
            } else if constexpr (StoreBF16 && !StoreFP8) {
                if (norm_valid) *reinterpret_cast<uint4*>(norm_y_row + h) = output;
            } else {
                token_amax = max(token_amax, store_norm<H, StoreBF16, StoreFP8, SFBlockM, 1, PerTokenFP8>(
                    a, &output, norm_t, h, norm_y_row + h, norm_valid));
            }
        }
        if constexpr (PerTokenFP8) {
            #pragma unroll
            for (int shift = 1; shift < 32; shift <<= 1)
                token_amax = max(token_amax, __shfl_xor_sync(0xffffffff, token_amax, shift));
            if (lane == 0) fst.warp_amax[warp] = token_amax;
            asm volatile("bar.sync 2, 128;" ::: "memory");
            if (norm_valid) {
                const uint32_t amax = max(max(fst.warp_amax[0], fst.warp_amax[1]),
                                          max(fst.warp_amax[2], fst.warp_amax[3]));
                const float clamped = fmaxf(__bfloat162float(__ushort_as_bfloat16(amax)), 1e-4f);
                const float scale = clamped * (1.f / 448.f);
                const float fp8_inv = (1.f / clamped) * 448.f;
                if (tid == 0)
                    reinterpret_cast<float*>(a.primary_sf)[int64_t(norm_t) * a.sf_stride_token] = scale;
                uint8_t* dst = a.y_fp8 + int64_t(norm_t) * H + tid * 8;
                #pragma unroll
                for (int pack = 0; pack < Packs; ++pack) {
                    const uint4 in = norm_out[pack];
                    if constexpr (StoreBF16)
                        *reinterpret_cast<uint4*>(norm_y_row + pack * 1024 + tid * 8) = in;
                    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&in);
                    uint2 packed;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float2 lo = __bfloat1622float2(pairs[i * 2]);
                        const float2 hi = __bfloat1622float2(pairs[i * 2 + 1]);
                        reinterpret_cast<uint32_t*>(&packed)[i] = __hg_fp8x4_e4m3(
                            make_float4(lo.x * fp8_inv, lo.y * fp8_inv, hi.x * fp8_inv, hi.y * fp8_inv)).__x;
                    }
                    *reinterpret_cast<uint2*>(dst + pack * 1024) = packed;
                }
            }
        }
    } else if (is_mix) {
        const int mix_w = warp - NormWarps;
        const int mt = mb * TileM + split;
        const bool m_valid = !TailRows || mt < tokens;
        const int safe_row = m_valid ? split : 0;
        constexpr int SplitsPerWarp = S / MixWarps; // 8
        const float* mp_w = a.partials + (int64_t(mb * TileM + safe_row) * S + mix_w * SplitsPerWarp) * DecPStride;
        float cur[SplitsPerWarp];
        #pragma unroll
        for (int j = 0; j < SplitsPerWarp; ++j)
            if (lane < 25) cur[j] = mp_w[j * DecPStride + lane];
        float mix_v = 0.f;
        #pragma unroll
        for (int j = 0; j < SplitsPerWarp; ++j)
            if (lane < 25) mix_v += cur[j];
        if (mix_w > 0 && lane < 25) fst.mix_smem[mix_w][lane] = mix_v;
        asm volatile("bar.sync 6, 128;" ::: "memory");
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
#endif
}

template<int H, int S, int Iters, bool FullRows=false, bool SingleKernel=false, bool LocalCompletion=false,
         int SingleTileM=32, int TaskSplits=2, bool TailRows=false, bool TailTokens=false, bool VectorCoefficients=true,
         bool StoreBF16=true, bool StoreFP8=false, int SFBlockM=0, bool PerTokenFP8=false, bool Shifted=true, int StreamChunk=0,
         bool CompactK=false, bool PerGroupBarrier=false, bool FnBf16=false>
__device__ __forceinline__ void ppu_mega_mhc_device(Args a) {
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
                        "l"((uint64_t)(H*2)), "l"((uint64_t)(H*2*tokens)),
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
                                old[j][0]=__bfloat162float(value[z]);
                                old[j][1]=__bfloat162float(value[z+1]);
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
                                const auto rounded=__floats2bfloat162_rn(v0,v1);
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
                                const float2 v=__bfloat1622float2(rounded);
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
                                if constexpr (FnBf16) {
                                    asm volatile("ppu.st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                        :: "l"(residual_out+route*H+half*8),
                                           "r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w));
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
                                auto packed=__floats2bfloat162_rn(u[z],u[z+1]);
                                reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z/2]=packed;
                                if(part!=1) {
                                    float2 v=__bfloat1622float2(packed);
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
                                const float2 pair=__bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(&packed[j])[z/2]);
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
                                const auto rounded=__floats2bfloat162_rn(v0,v1);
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
                                const float2 v=__bfloat1622float2(rounded);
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
                                auto packed=__floats2bfloat162_rn(u[z],u[z+1]);
                                reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z/2]=packed;
                                float2 v=__bfloat1622float2(packed);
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
                        for(int z=0;z<16;++z) old[j][z]=__bfloat162float(v[z]);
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
                            auto packed=__floats2bfloat162_rn(v0,v1);
                            reinterpret_cast<__ppu_bfloat162*>(&packed_r)[z/2]=packed;
                            float2 v=__bfloat1622float2(packed);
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
                            auto packed=__floats2bfloat162_rn(u[z],u[z+1]);
                            reinterpret_cast<__ppu_bfloat162*>(&packed_u)[z/2]=packed;
                            float2 v=__bfloat1622float2(packed);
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
                            asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(smem_u32(sB + b16_n * K + b16_col)));
                            asm volatile("ppu.tc02.ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                : "=r"(b4), "=r"(b5) : "r"(smem_u32(sB + b8_n * K + b8_col)));
                            asm volatile(
                                "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%12,%13,%14,%15}, {%16,%17,%18,%19}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                                "ppu.tc02.mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%20,%21}, {%8,%9,%10,%11};\n"
                                : "+&f"(acc[0]), "+&f"(acc[1]), "+&f"(acc[2]), "+&f"(acc[3]),
                                  "+&f"(acc[4]), "+&f"(acc[5]), "+&f"(acc[6]), "+&f"(acc[7]),
                                  "+&f"(acc[8]), "+&f"(acc[9]), "+&f"(acc[10]), "+&f"(acc[11])
                                : "r"(next_a_bf16[ks][0]), "r"(next_a_bf16[ks][1]), "r"(next_a_bf16[ks][2]), "r"(next_a_bf16[ks][3]),
                                  "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5));
                            if constexpr (UseBf16TcSq) {
                                asm volatile(
                                    "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%8,%10,%9,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                                    : "+&f"(sq_mat[0]), "+&f"(sq_mat[1]), "+&f"(sq_mat[2]), "+&f"(sq_mat[3]),
                                      "+&f"(sq_mat[4]), "+&f"(sq_mat[5]), "+&f"(sq_mat[6]), "+&f"(sq_mat[7])
                                    : "r"(next_a_bf16[ks][0]), "r"(next_a_bf16[ks][1]), "r"(next_a_bf16[ks][2]), "r"(next_a_bf16[ks][3]));
                            }
                            asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(smem_u32(sB_lo + b16_n * K + b16_col)));
                            asm volatile("ppu.tc02.ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                : "=r"(b4), "=r"(b5) : "r"(smem_u32(sB_lo + b8_n * K + b8_col)));
                            asm volatile(
                                "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%12,%13,%14,%15}, {%16,%17,%18,%19}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                                "ppu.tc02.mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%20,%21}, {%8,%9,%10,%11};\n"
                                : "+&f"(acc[0]), "+&f"(acc[1]), "+&f"(acc[2]), "+&f"(acc[3]),
                                  "+&f"(acc[4]), "+&f"(acc[5]), "+&f"(acc[6]), "+&f"(acc[7]),
                                  "+&f"(acc[8]), "+&f"(acc[9]), "+&f"(acc[10]), "+&f"(acc[11])
                                : "r"(next_a_bf16[ks][0]), "r"(next_a_bf16[ks][1]), "r"(next_a_bf16[ks][2]), "r"(next_a_bf16[ks][3]),
                                  "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5));
                        }
                    } else {
                        const __ppu_bfloat16* sA = inputs[route];
                        #pragma unroll
                        for (int ks = 0; ks < Packets; ++ks) {
                            const int a_col = (ks * 16 + (tile_id >> 1) * 8) ^ a_swz;
                            const int b16_col = (ks * 16 + (tile_id & 1) * 8) ^ b16_swz;
                            const int b8_col = (ks * 16 + (tile_id & 1) * 8) ^ b8_swz;
                            uint32_t a0, a1, a2, a3, b0, b1, b2, b3, b4, b5;
                            asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_u32(sA + a_row * K + a_col)));
                            asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(smem_u32(sB + b16_n * K + b16_col)));
                            asm volatile("ppu.tc02.ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                : "=r"(b4), "=r"(b5) : "r"(smem_u32(sB + b8_n * K + b8_col)));
                            asm volatile(
                                "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%12,%13,%14,%15}, {%16,%17,%18,%19}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                                "ppu.tc02.mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%20,%21}, {%8,%9,%10,%11};\n"
                                : "+&f"(acc[0]), "+&f"(acc[1]), "+&f"(acc[2]), "+&f"(acc[3]),
                                  "+&f"(acc[4]), "+&f"(acc[5]), "+&f"(acc[6]), "+&f"(acc[7]),
                                  "+&f"(acc[8]), "+&f"(acc[9]), "+&f"(acc[10]), "+&f"(acc[11])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                                  "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5));
                            if constexpr (UseBf16TcSq) {
                                asm volatile(
                                    "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%8,%10,%9,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                                    : "+&f"(sq_mat[0]), "+&f"(sq_mat[1]), "+&f"(sq_mat[2]), "+&f"(sq_mat[3]),
                                      "+&f"(sq_mat[4]), "+&f"(sq_mat[5]), "+&f"(sq_mat[6]), "+&f"(sq_mat[7])
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3));
                            }
                            asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(smem_u32(sB_lo + b16_n * K + b16_col)));
                            asm volatile("ppu.tc02.ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                : "=r"(b4), "=r"(b5) : "r"(smem_u32(sB_lo + b8_n * K + b8_col)));
                            asm volatile(
                                "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%12,%13,%14,%15}, {%16,%17,%18,%19}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                                "ppu.tc02.mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%20,%21}, {%8,%9,%10,%11};\n"
                                : "+&f"(acc[0]), "+&f"(acc[1]), "+&f"(acc[2]), "+&f"(acc[3]),
                                  "+&f"(acc[4]), "+&f"(acc[5]), "+&f"(acc[6]), "+&f"(acc[7]),
                                  "+&f"(acc[8]), "+&f"(acc[9]), "+&f"(acc[10]), "+&f"(acc[11])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                                  "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5));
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
                                asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                    : "=r"(next_a_bf16[ks][0]), "=r"(next_a_bf16[ks][1]), "=r"(next_a_bf16[ks][2]), "=r"(next_a_bf16[ks][3])
                                    : "r"(smem_u32(sA3 + a_row * K + a_col)));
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
                                const float2 v = __bfloat1622float2(rounded);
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
                    r[i]=__bfloat162float(inputs[route][row*64+(k^((row&7)*8))]);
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
                                const float2 v=__bfloat1622float2(rounded);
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
                ? ((mb/(64/M))*S*64+split*64+(mb%(64/M))*M)*P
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
                           StoreBF16,StoreFP8,SFBlockM,PerTokenFP8,Shifted,TaskSplits,CompactK,PerGroupBarrier,UsePhaseBarrier>(
            a,&storage,cooperative_task,phase_target);
    }
    if constexpr(!SingleKernel) {
        for(int task=blockIdx.x;task<(tokens+3)/4;task+=gridDim.x) {
            int mb=task/16, row=(task%16)*4;
            cutlass::Barrier::wait_eq(a.counters,tid,mb,S);
            finish<H,S,Iters,FullRows,StoreBF16,StoreFP8,SFBlockM,PerTokenFP8,Shifted>(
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
}

#endif // DG_MHC_ARGS_ONLY
