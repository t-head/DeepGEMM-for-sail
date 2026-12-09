#pragma once
// Isolated whole-K arithmetic probe; current data and flags on every replay.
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
