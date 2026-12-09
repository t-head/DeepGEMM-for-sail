#pragma once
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
