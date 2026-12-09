// Convert each FP8 panel once per CTA, then share exact F16 values across
// output warps. Two raw K128 stages overlap AIU with compute; one decoded
// panel is reused after the loop-entry CTA barrier. This uses the same
// 512 bytes per row as two in-place stages without a whole-panel RF copy.
// Each zero-start K16 Tensor result is joined in FP32 within its K32 group;
// only then are the original A and B exponent scales applied, in order.
template<typename Out,int Reuse>
__device__ void aiu_k32_inline_bf16(BlockArgs p) {
    constexpr int BM=16*Reuse,Rows=BM+64,Threads=128,Chunks=Rows*16/Threads;
    __shared__ __align__(128) uint8_t raw_panel[2][Rows][128];
    __shared__ __align__(128) uint32_t decoded[Rows][64];
    const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
    const int m0=blockIdx.y*BM,n0=blockIdx.x*64;
    const int i=lane/4,j=warp*16+2*(lane%4);
    auto issue=[&](int g) {
        auto* raw=&raw_panel[g%2][0][0];
        if(warp==0)panel_to_tsm<BM,128>(raw,p.a,p.m,p.pitch_a,m0,(g/2)*384+(g%2)*128);
        if(warp==1)panel_to_tsm<64,128>(raw+BM*128,p.b,p.n,p.pitch_b,n0,g*128);
        asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    };
    float acc[Reuse][8]={};
    issue(0);
    for(int g=0;g<p.k/128;++g) {
        asm volatile("ppu.cp.async.wait_all;" ::: "memory");
        __syncthreads();
        if(g+1<p.k/128)issue(g+1);
        const auto* raw=reinterpret_cast<const uint2*>(&raw_panel[g%2][0][0]);
        #pragma unroll
        for(int c=0;c<Chunks;++c) {
            const int v=tid+c*Threads,row=v/16,k=(v%16)*8;
            const uint2 packed=raw[v];
            const uint32_t words[2]={packed.x,packed.y};
            cutlass::AlignedArray<uint32_t,4,16> expanded;
            #pragma unroll
            for(int q=0;q<4;++q) {
                const uint16_t pair=uint16_t(words[q/2]>>(16*(q%2)));
                asm("ppu.cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(expanded[q]) : "h"(pair));
            }
            *reinterpret_cast<cutlass::AlignedArray<uint32_t,4,16>*>(
                &decoded[row][(k/2)^((row&7)*4)])=expanded;
        }
        __syncthreads();
        const uint32_t bs[4]={scale_word(p.sb,n0+j,g),scale_word(p.sb,n0+j+1,g),
            scale_word(p.sb,n0+j+8,g),scale_word(p.sb,n0+j+9,g)};
        uint32_t aword0[Reuse],aword1[Reuse];
        #pragma unroll
        for(int t=0;t<Reuse;++t) {
            aword0[t]=scale_word(p.sa,min(m0+16*t+i,p.m-1),g);
            aword1[t]=scale_word(p.sa,min(m0+16*t+i+8,p.m-1),g);
        }
        #pragma unroll
        for(int part=0;part<4;++part) {
            uint32_t bf[2][4];
            #pragma unroll
            for(int sub=0;sub<2;++sub) {
                const int row=BM+warp*16+lane%16;
                const int col=((part*2+sub)*8+(lane/16)*4)^((row&7)*4);
                const uint32_t addr=deep_gemm::arch::smem_ptr_to_uint(&decoded[row][col]);
                asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bf[sub][0]),"=r"(bf[sub][2]),"=r"(bf[sub][1]),"=r"(bf[sub][3]) : "r"(addr));
            }
            #pragma unroll
            for(int t=0;t<Reuse;++t) {
                float partial[8];
                #pragma unroll
                for(int sub=0;sub<2;++sub) {
                    uint32_t a[4];
                    const int row=16*t+lane%16;
                    const int col=((part*2+sub)*8+(lane/16)*4)^((row&7)*4);
                    const uint32_t addr=deep_gemm::arch::smem_ptr_to_uint(&decoded[row][col]);
                    asm volatile("ppu.tc02.ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3},[%4];"
                        : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(addr));
                    float v[8];
                    cute::PPU0015_16x16x16_F32F16F16F32_TN::fma(
                        v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],a[0],a[1],a[2],a[3],
                        bf[sub][0],bf[sub][1],bf[sub][2],bf[sub][3],
                        0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
                    #pragma unroll
                    for(int r=0;r<8;++r) {
                        if(sub==0)partial[r]=v[r];else partial[r]+=v[r];
                    }
                }
                #pragma unroll
                for(int r=0;r<8;++r)
                    acc[t][r]+=(partial[r]*exponent_scale((r/2%2)?aword1[t]:aword0[t],part))
                        *exponent_scale(bs[(r/4)*2+r%2],part);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<Reuse;++t) {
        #pragma unroll
        for(int r=0;r<8;++r) {
            const int m=m0+16*t+i+(r/2%2)*8,n=n0+j+(r/4)*8+r%2;
            if(m<p.m)static_cast<Out*>(p.out)[m*p.pitch_d+n]=Out(acc[t][r]);
        }
    }
}
