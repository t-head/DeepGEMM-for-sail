#pragma once

#include <deep_gemm/impls/dense_fused.cuh>

// Included after dense_fused.cuh defines SafeScaleRange and the repair path.
// Power-of-two normalization keeps normal E4M3 values exact; values entering
// the subnormal range use the SDK's round-to-nearest-even FP8 conversion.
// Each 16-byte packet shares address arithmetic and one K32 scale delta.
namespace deep_gemm::dense_fused {
__device__ int max4(uint32_t w){
 return max(max(int(w&255u),int((w>>8)&255u)),max(int((w>>16)&255u),int(w>>24)));
}
__device__ __forceinline__ uint32_t rescale_word_factor(uint32_t v,__half2 factor){
 uint32_t result=0;
 #pragma unroll
 for(int pair=0;pair<2;++pair){
  const __half2 h=static_cast<__half2>(__hg_cvt_fp8x2_to_halfraw2(uint16_t(v>>(16*pair)),__HG_E4M3));
  const __half2 scaled=__hmul2(h,factor);
  result|=uint32_t(__hg_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(scaled),__HG_SATFINITE,__HG_E4M3))<<(16*pair);
 }
 return result;
}
// Each lane owns one aligned 16-byte vector with one K32 scale delta.
// Construct the factor once: putting its branches inside each word helper
// emits redundant mask, integer and move instructions in the current SDK.
__device__ __forceinline__ uint4 rescale_vector(uint4 v,int shift){
 if(shift==0)return v;
 // Packed FP16 multiply is exact for every value relevant to E4M3 rounding.
 // At shift >= 20 even 448 scales below half the minimum E4M3 subnormal.
 const uint16_t bits=shift<=14?uint16_t((15-shift)<<10):
                     (shift<20?uint16_t(1u<<(24-shift)):0);
 const __half2 factor=__halves2half2(__ushort_as_half(bits),__ushort_as_half(bits));
 return make_uint4(rescale_word_factor(v.x,factor),rescale_word_factor(v.y,factor),
                   rescale_word_factor(v.z,factor),rescale_word_factor(v.w,factor));
}
__device__ void reblock_a(const uint8_t* in,const int32_t* sf,uint8_t* out,float* new_sf,
                          int m,int k,int sf_pitch,int out_pitch,uint8_t* unsafe_rows=nullptr){
 const int row=blockIdx.y*16+threadIdx.x/8,col=(threadIdx.x%8)*16,g=blockIdx.x;
 if(row>=m)return;
 if(g==0 && unsafe_rows){
  SafeScaleRange<false> range(k);
  unsigned bad=0;
  for(int group=col/16;group<k/128;group+=8){
   const uint32_t scales=sf[row+int64_t(group)*sf_pitch];
   #pragma unroll
   for(int j=0;j<4;++j)bad|=!range.contains((scales>>(8*j))&255u);
  }
  const unsigned mask=0xffu<<((threadIdx.x%32)&~7);
  #pragma unroll
  for(int delta=4;delta;delta/=2)bad|=__shfl_xor_sync(mask,bad,delta,8);
  if(col==0)unsafe_rows[row]=uint8_t(bad!=0);
 }
 const uint32_t word=sf[row+int64_t(g)*sf_pitch];
 const int exponent=max4(word),old=int((word>>(8*(col/32)))&255u);
 const uint8_t* src=in+int64_t(row)*(k/256)*384+(g/2)*384+(g%2)*128+col;
 const uint4 value=*reinterpret_cast<const uint4*>(src);
 *reinterpret_cast<uint4*>(out+int64_t(row)*k+g*128+col)=rescale_vector(value,exponent-old);
 if(col==0)new_sf[int64_t(g)*out_pitch+row]=__int_as_float(exponent==0?0x00400000u:(exponent==255?0x7fc00000u:uint32_t(exponent)<<23));
}
template<int Rows>
__device__ void reblock_b(const uint8_t* in,const int32_t* sf,uint8_t* out,float* new_sf,
                          int n,int k,int sf_pitch,uint8_t* unsafe_rows=nullptr){
 __shared__ uint32_t words[128];__shared__ int maxima[4];__shared__ unsigned bad_warps[4];
 const int tid=threadIdx.x,g=blockIdx.x,base=blockIdx.y*128,row=base+tid;
 const uint32_t word=row<n?uint32_t(sf[row+int64_t(g)*sf_pitch]):0;
 words[tid]=word;int exponent=max4(word);
 #pragma unroll
 for(int delta=16;delta;delta/=2)exponent=max(exponent,__shfl_xor_sync(0xffffffffu,exponent,delta));
 if(tid%32==0)maxima[tid/32]=exponent;
 const bool validate=unsafe_rows && blockIdx.x==0 && blockIdx.z==0;
 if(validate){
  SafeScaleRange<false> range(k);
  unsigned bad=0;
  if(row<n)for(int group=0;group<k/128;++group){
   const uint32_t scales=sf[row+int64_t(group)*sf_pitch];
   #pragma unroll
   for(int j=0;j<4;++j)bad|=!range.contains((scales>>(8*j))&255u);
  }
  bad=__any_sync(0xffffffffu,bad);
  if(tid%32==0)bad_warps[tid/32]=bad;
 }
 __syncthreads();
 if(validate && row<n)unsafe_rows[row]=uint8_t((bad_warps[0]|bad_warps[1]|bad_warps[2]|bad_warps[3])!=0);
 exponent=max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]));
 static_assert(Rows==16 || Rows==32 || Rows==64 || Rows==128);
 const int first=int(blockIdx.z)*Rows, col=(tid%8)*16;
 #pragma unroll
 for(int step=0;step<Rows/16;++step){
  const int local=first+tid/8+step*16,r=base+local;
  if(r<n){
   const int old=int((words[local]>>(8*(col/32)))&255u);
   const int64_t offset=int64_t(r)*k+g*128+col;
   *reinterpret_cast<uint4*>(out+offset)=rescale_vector(*reinterpret_cast<const uint4*>(in+offset),exponent-old);
  }
 }
 if(tid==0 && blockIdx.z==0)new_sf[int64_t(blockIdx.y)*(k/128)+g]=__int_as_float(exponent==0?0x00400000u:(exponent==255?0x7fc00000u:uint32_t(exponent)<<23));
}

__device__ void prepare_segmented_reblock_a(ReblockOperandArgs p) {
    reblock_a(p.input,p.scales,p.output,p.output_scales,p.rows,p.k,
              p.scale_pitch,p.output_scale_pitch,p.unsafe_rows);
}
template<int Rows>
__device__ void prepare_segmented_reblock_b(ReblockOperandArgs p) {
    reblock_b<Rows>(p.input,p.scales,p.output,p.output_scales,p.rows,p.k,
              p.scale_pitch,p.unsafe_rows);
}
} // namespace deep_gemm::dense_fused

// Included after dense_fused.cuh defines the striped FP8 kernel.
// Split-K changes only the grouping of FP32 additions. Safe exponent products
// combine algebraically; exceptional inputs are recomputed in the established
// unsplit K32 order. Numerical acceptance remains the Sail FP8 policy.
namespace deep_gemm::dense_fused {
__device__ void combined_striped_partial(BlockArgs p,int original_k,uint8_t* flags) {
    const int lane = threadIdx.x % 32;
    const int first_n = blockIdx.x * 16 + (threadIdx.x / 32) * 4;
    const int slice = (lane / 4) % 4;
    const int offset = 32 * slice + 8 * (lane % 4);
    const auto b0 = p.b + (first_n + lane / 16) * p.pitch_b;
    const auto b1 = b0 + 2 * p.pitch_b;
    const int output_row = first_n + (lane % 4) / 2 + 2 * (lane / 16);
    float sum = 0; unsigned bad=0;
    const SafeScaleRange<false> range(original_k);
    for (int group = 0; group < p.k / 128; ++group) {
        const int64_t ka = int64_t(group / 2) * 384 + (group % 2) * 128;
        const auto a = *reinterpret_cast<const uint2*>(p.a + ka + offset);
        const auto x = *reinterpret_cast<const uint2*>(b0 + group * 128 + offset);
        const auto y = *reinterpret_cast<const uint2*>(b1 + group * 128 + offset);
        const uint32_t wa=scale_word(p.sa,0,group),wb=scale_word(p.sb,output_row,group);
        const unsigned ea=(wa>>(8*slice))&255u,eb=(wb>>(8*slice))&255u;
        bad|=!range.contains(ea) || !range.contains(eb);
        // SafeScaleRange guarantees a normal finite combined power of two,
        // normal scaled FP8 products and a finite full absolute dot sum.
        // For unsafe codes the result is ignored by the exact old-order
        // fallback in segmented_split_reduce; no extra acceptance threshold is used.
        const float factor=__int_as_float(uint32_t(ea+eb-127u)<<23);
        float v[8];
        cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
            v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
            a.x,a.x,a.y,a.y,x.x,x.y,y.x,y.y,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
        const float near = (slice % 2) ? v[1] : v[0];
        const float far = (slice % 2) ? v[5] : v[4];
        sum += (lane < 16 ? near : far) * factor;
    }
    const int n = lane % 4;
    float dot = 0;unsigned unsafe=0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int source = (n / 2) * 16 + 4 * t + 2 * (n % 2) + t / 2;
        dot += __shfl_sync(0xffffffffu, sum, source);
        unsafe|=__shfl_sync(0xffffffffu,bad,source);
    }
    if (lane < 4) {
        static_cast<float*>(p.out)[first_n+n]=dot;
        flags[first_n+n]=uint8_t(unsafe!=0);
    }
}

__device__ void segmented_split_partial(SegmentedSplitArgs args){
 BlockArgs p=args.original;
 const int chunk=args.chunk;float* scratch=args.partials;uint8_t* flags=args.unsafe;
 const int begin=int(blockIdx.z)*chunk,original_k=p.k;
 p.a+=int64_t(begin/256)*384;p.b+=begin;
 p.sa.data=static_cast<const uint32_t*>(p.sa.data)+int64_t(begin/128)*p.sa.k_stride;
 p.sb.data=static_cast<const uint32_t*>(p.sb.data)+int64_t(begin/128)*p.sb.k_stride;
 p.out=scratch+int64_t(blockIdx.z)*p.n;
 p.k=min(chunk,original_k-begin);
 combined_striped_partial(p,original_k,flags+int64_t(blockIdx.z)*p.n);
}

__device__ void segmented_split_reduce(SegmentedSplitArgs args){
 const BlockArgs original=args.original;
 const float* scratch=args.partials;const uint8_t* flags=args.unsafe;const int parts=args.parts;
 const int lane=int(threadIdx.x)%32;
 const int col=int(blockIdx.x)*16+(int(threadIdx.x)/32)*4+lane;
 float sum=0;unsigned unsafe=0;
 if(lane<4){
  for(int part=0;part<parts;++part){
   const int64_t index=int64_t(part)*original.n+col;
   sum+=scratch[index];unsafe|=flags[index];
  }
  unsafe|=!isfinite(sum);
 }
 // A striped warp owns exactly these four columns. Its vote is uniform
 // across all 32 lanes; striped_gemv has no CTA barrier. This removes the
 // full-CTA vote and only recomputes the affected four-column warp.
 // Partial sums and exceptional fallback retain their established order.
 if(__any_sync(0xffffffffu,unsafe)){
  striped_gemv<true,BF16>(original);
 }else if(lane<4){
  static_cast<BF16*>(original.out)[col]=BF16(sum);
 }
}

} // namespace deep_gemm::dense_fused

// Included after the existing exact K32 repair arithmetic is defined.
namespace deep_gemm::dense_fused {
// Flags are invocation-local bytes; A begins at an aligned allocation and
// every scan begins at a multiple of 64 rows. Never read past the last row.
__device__ __forceinline__ unsigned scan_a_flags(const uint8_t* flags,
                                                int first, int end) {
    unsigned bad = 0;
    for (int row = first + int(threadIdx.x) * 16; row < end; row += 128 * 16) {
        if (row + 16 <= end) {
            const uint4 word = *reinterpret_cast<const uint4*>(flags + row);
            bad |= word.x | word.y | word.z | word.w;
        } else {
            for (int tail = row; tail < end; ++tail) bad |= flags[tail];
        }
    }
    return bad;
}

__device__ void repair_segmented_vector_flags(BlockArgs p) {
    const int mt = (p.m + 63) / 64;
    const int rows_per_strip = ((mt + int(gridDim.y) - 1) / int(gridDim.y)) * 64;
    const int first = int(blockIdx.y) * rows_per_strip;
    const int end = min(first + rows_per_strip, p.m);
    const int n0 = int(blockIdx.x) * 64, tid = int(threadIdx.x);
    // B flags may be unaligned after the M-byte A prefix. Preserve the
    // generic per-row B check; no assumption about common metadata is needed.
    const bool unsafe_b = tid < 64 && p.unsafe_b[n0 + tid];
    const unsigned unsafe_a = scan_a_flags(p.unsafe_a, first, end);
    if (!__syncthreads_or(unsafe_b || unsafe_a)) return;
    for (int m0 = first; m0 < end; m0 += 64) {
        const unsigned tile_unsafe = scan_a_flags(p.unsafe_a, m0, min(m0 + 64, end));
        if (__syncthreads_or(unsafe_b || tile_unsafe))
            compute_tile<true, false, false, BF16>(p, m0, n0);
    }
}

// Each queue owns a residue class of logical 64x64 tiles. The host chooses
// a partition count coprime to N/64: successive M tiles in an exceptional
// B column then visit different queues instead of serializing in one CTA.
__device__ void collect_segmented_repairs(RepairQueueArgs q) {
    const BlockArgs p=q.original;int* queues=q.tasks;const int capacity=q.capacity;
    __shared__ int count;
    if(threadIdx.x==0)count=0;
    __syncthreads();
    const int nt=p.n/64,mt=(p.m+63)/64,partitions=int(gridDim.x);
    int* queue=queues+int64_t(blockIdx.x)*(capacity+1);
    for(int tile=int(blockIdx.x)+int(threadIdx.x)*partitions;
        tile<mt*nt;tile+=128*partitions) {
        const int m0=(tile/nt)*64,n0=(tile%nt)*64,end=min(m0+64,p.m);
        unsigned bad=0;
        // A flags begin at an aligned allocation and m0 is a multiple of64.
        // The last partial vector uses scalar bytes, so no OOB read occurs.
        for(int row=m0;row<end;row+=16) {
            if(row+16<=end) {
                const uint4 w=*reinterpret_cast<const uint4*>(p.unsafe_a+row);
                bad|=w.x|w.y|w.z|w.w;
            } else {
                for(int j=row;j<end;++j)bad|=p.unsafe_a[j];
            }
        }
        // Only the reblock producer may call this kernel. It writes the
        // same unsafe flag to all128 rows of a shared B scale block.
        bad|=p.unsafe_b[n0];
        if(bad)queue[atomicAdd(&count,1)]=tile;
    }
    __syncthreads();
    if(threadIdx.x==0)queue[capacity]=count;
}

__device__ void repair_segmented_queue(RepairQueueArgs q) {
    const BlockArgs p=q.original;const int* queues=q.tasks;const int capacity=q.capacity;
    const int* queue=queues+int64_t(blockIdx.x)*(capacity+1);
    const int count=queue[capacity],nt=p.n/64;
    for(int i=0;i<count;++i) {
        const int tile=queue[i];
        compute_tile<true,false,false,BF16>(p,(tile/nt)*64,(tile%nt)*64);
    }
}

} // namespace deep_gemm::dense_fused

namespace deep_gemm::dense_fused {
__device__ void prepare_whole_k_metadata(ReblockPairArgs p) {
    const int a_tiles=(p.a.rows+127)/128;
    const bool left=int(blockIdx.x)<a_tiles;
    const auto arg=left?p.a:p.b;
    const int row=(left?int(blockIdx.x):int(blockIdx.x)-a_tiles)*128+threadIdx.x;
    if(row>=arg.rows)return;
    SafeScaleRange<false> range(arg.k);
    unsigned bad=0;
    int largest=0,smallest=255;
    for(int g=0;g<arg.k/128;++g) {
        const uint32_t word=arg.scales[row+int64_t(g)*arg.scale_pitch];
        #pragma unroll
        for(int j=0;j<4;++j) {
            const int e=int((word>>(8*j))&255u);
            largest=max(largest,e);smallest=min(smallest,e);
            bad|=!range.contains(e);
        }
    }
    // Explicit numerical domain, not a fitted performance condition.
    // Wider exponent ranges use the original K32 repair after the fast GEMM.
    bad|=largest-smallest>4;
    // Match the formal repair queue contract: each N128 B block has
    // one current exception status. A flags remain independently per row.
    // B has no tail because the public segmented layout requires N%128=0.
    if(!left)bad=__syncthreads_or(bad);
    arg.unsafe_rows[row]=uint8_t(bad!=0);
    arg.output_scales[row]=__int_as_float(largest==0?0x00400000u:
        (largest==255?0x7fc00000u:uint32_t(largest)<<23));
}

template<int BRows>
__device__ void convert_whole_k_operands(ReblockPairArgs p) {
    const int a_planes=(p.a.rows+15)/16,plane=blockIdx.y,g=blockIdx.x;
    const int tid=threadIdx.x,col=(tid%8)*16;
    const bool left=plane<a_planes;
    const auto arg=left?p.a:p.b;
    const int base=left?plane*16:(plane-a_planes)*BRows;
    #pragma unroll
    for(int step=0;step<BRows/16;++step) {
        if(left && step)break;
        const int row=base+tid/8+step*16;
        if(row>=arg.rows)continue;
        const int exponent=int((__float_as_uint(arg.output_scales[row])>>23)&255u);
        const uint32_t word=arg.scales[row+int64_t(g)*arg.scale_pitch];
        const int old=int((word>>(8*(col/32)))&255u);
        const int64_t dst=int64_t(row)*arg.k+g*128+col;
        const int64_t src=left?int64_t(row)*(arg.k/256)*384+(g/2)*384+(g%2)*128+col:dst;
        *reinterpret_cast<uint4*>(arg.output+dst)=rescale_vector(
            *reinterpret_cast<const uint4*>(arg.input+src),exponent-old);
    }
}

}
