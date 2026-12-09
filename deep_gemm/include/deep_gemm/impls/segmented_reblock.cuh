#pragma once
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
