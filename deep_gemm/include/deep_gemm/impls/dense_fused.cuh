#pragma once
#include <cutlass/bfloat16.h>
#include <cutlass/array.h>
#include <hggc_fp8.h>
#include <deep_gemm/mma/k32_scaled_fp4.cuh>
#include <cute/arch/mma_ppu0015.hpp>
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {
using BF16 = cutlass::bfloat16_t;

template <bool Bias>
__device__ void add_norm(RowArgs p) {
    const int lane = threadIdx.x;
    const int64_t row = int64_t(blockIdx.x) * 1024;
    auto residual = static_cast<BF16*>(p.residual) + row;
    auto out = static_cast<BF16*>(p.out) + row;
    BF16 saved[4];
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 256;
        float x = p.product[row + col];
        if constexpr (Bias) x += float(static_cast<const BF16*>(p.bias)[col]);
        saved[j] = BF16(x + float(residual[col]));
        residual[col] = saved[j];
        sum = fmaf(float(saved[j]), float(saved[j]), sum);
    }
    __shared__ float sums[8];
    for (int delta = 16; delta; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (lane % 32 == 0) sums[lane / 32] = sum;
    __syncthreads();
    if (lane < 32) {
        sum = lane < 8 ? sums[lane] : 0;
        for (int delta = 4; delta; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta);
        if (lane == 0) sums[0] = rsqrtf(sum / 1024.f + 1e-6f);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 256;
        out[col] = BF16((float(saved[j]) * float(static_cast<const BF16*>(p.gamma)[col])) * sums[0]);
    }
}

__device__ void swiglu(RowArgs p) {
    const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    const auto row = idx / 2816;
    const auto gate = p.product[row * 5632 + idx % 2816];
    const auto up = p.product[row * 5632 + idx % 2816 + 2816];
    static_cast<BF16*>(p.out)[idx] = BF16((gate * __ppu_sgmdf(gate)) * up);
}

// Four adjacent channels per vector for the fixed-width epilogues.
using BF16x4 = cutlass::AlignedArray<BF16,4,8>;
using F32x4 = cutlass::AlignedArray<float,4,16>;

// One CTA owns all 1024 channels. Both paths reduce the same rounded residual.
template <bool AddProjection, bool Bias>
__device__ void normalize_row(RowArgs p) {
    constexpr int threads = AddProjection ? 256 : 128;
    constexpr int vectors = 256/threads;
    const int tid = threadIdx.x;
    const int64_t base = int64_t(blockIdx.x) * 256;
    BF16x4 x[vectors];
    float sum = 0;
    #pragma unroll
    for (int j=0; j<vectors; ++j) {
        const int col = tid+j*threads;
        x[j] = static_cast<const BF16x4*>(p.residual)[base+col];
        if constexpr (AddProjection) {
            auto z = reinterpret_cast<const F32x4*>(p.product)[base+col];
            if constexpr (Bias) {
                const auto b = static_cast<const BF16x4*>(p.bias)[col];
                #pragma unroll
                for (int v=0; v<4; ++v) z[v] += float(b[v]);
            }
            #pragma unroll
            for (int v=0; v<4; ++v) x[j][v] = BF16(z[v]+float(x[j][v]));
            static_cast<BF16x4*>(p.residual)[base+col] = x[j];
        }
        #pragma unroll
        for (int v=0; v<4; ++v) sum = fmaf(float(x[j][v]),float(x[j][v]),sum);
    }
    __shared__ float warp_sum[threads/32];
    #pragma unroll
    for (int delta=16; delta; delta/=2) sum += __shfl_down_sync(0xffffffff,sum,delta);
    if (tid%32 == 0) warp_sum[tid/32] = sum;
    __syncthreads();
    float total = (warp_sum[0]+warp_sum[1])+(warp_sum[2]+warp_sum[3]);
    if constexpr (threads == 256) total += (warp_sum[4]+warp_sum[5])+(warp_sum[6]+warp_sum[7]);
    const float inv = rsqrtf(total/1024.f+1e-6f);
    #pragma unroll
    for (int j=0; j<vectors; ++j) {
        const auto g = static_cast<const BF16x4*>(p.gamma)[tid+j*threads];
        BF16x4 out;
        #pragma unroll
        for (int v=0; v<4; ++v) out[v] = BF16((float(x[j][v])*float(g[v]))*inv);
        static_cast<BF16x4*>(p.out)[base+tid+j*threads] = out;
    }
}

__device__ void vector_swiglu(RowArgs p) {
    const int64_t row = blockIdx.x;
    for (int col = threadIdx.x + blockIdx.y*blockDim.x; col < 704; col += blockDim.x*gridDim.y) {
        const auto gate = reinterpret_cast<const F32x4*>(p.product)[row*1408+col];
        const auto up = reinterpret_cast<const F32x4*>(p.product)[row*1408+704+col];
        BF16x4 out;
        #pragma unroll
        for (int v=0; v<4; ++v) out[v] = BF16((gate[v]*__ppu_sgmdf(gate[v]))*up[v]);
        static_cast<BF16x4*>(p.out)[row*704+col] = out;
    }
}

__device__ float scale_at(Scales s, int row, int k) {
    const int group = k / s.gran_k;
    const auto offset = int64_t(row / s.gran_rows) * s.row_stride;
    if (!s.packed) return static_cast<const float*>(s.data)[offset + group * s.k_stride];
    const auto word = static_cast<const uint32_t*>(s.data)[offset + (group / 4) * s.k_stride];
    const uint32_t e = (word >> ((group % 4) * 8)) & 255;
    if (e == 0) return __uint_as_float(0x00400000u);
    return e == 255 ? __uint_as_float(0x7fc00000u) : __uint_as_float(e << 23);
}

// One MMA operand register holds four consecutive E4M3 elements. Every E2M1
// value has an exact E4M3 encoding, so mixed and packed inputs share the MMA.
template <bool FP4>
__device__ uint32_t operand(const uint8_t* data, int64_t pitch, int row, int rows, int k) {
    if (row >= rows) return 0;
    const auto ptr = data + row * pitch + (FP4 ? k / 2 : k);
    if constexpr (!FP4) {
        return uint32_t(ptr[0]) | uint32_t(ptr[1]) << 8 | uint32_t(ptr[2]) << 16 | uint32_t(ptr[3]) << 24;
    } else {
        constexpr uint8_t e4[8] = {0, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c};
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int nibble = (ptr[j / 2] >> (4 * (j % 2))) & 15;
            packed |= uint32_t(e4[nibble & 7] | ((nibble & 8) << 4)) << (j * 8);
        }
        return packed;
    }
}

// Lane/register mapping follows ACTLIZE's PPU0015_16x16x32 MMA_Traits.
// A segmented tile never crosses a 256-element boundary because K advances by 32.
template <bool Segmented, bool A4, bool B4, typename Out>
__device__ void block_gemm(BlockArgs p) {
    const int lane = threadIdx.x % 32;
    const int row0 = blockIdx.y * 16;
    const int col0 = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    if (col0 >= p.n) return;
    const int lo = lane / 4, kk = (lane % 4) * 4;
    float accum[8] = {};
    for (int k = 0; k < p.k; k += 32) {
        const int64_t segment = Segmented ? int64_t(k / 256) * 384 : 0;
        const int ak = Segmented ? k % 256 : k;
        uint32_t a[4], b[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            a[r] = operand<A4>(p.a + segment, p.pitch_a, row0 + lo + 8 * (r % 2), p.m, ak + kk + 16 * (r / 2));
            b[r] = operand<B4>(p.b, p.pitch_b, col0 + lo + 8 * (r / 2), p.n, k + kk + 16 * (r % 2));
        }
        float v[8];
        cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
            a[0],a[1],a[2],a[3],b[0],b[1],b[2],b[3],0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = row0 + lo + ((r / 2) % 2) * 8;
            const int col = col0 + (lane % 4) * 2 + (r % 2) + (r / 4) * 8;
            if (row < p.m && col < p.n)
                accum[r] += (v[r] * scale_at(p.sa, row, k)) * scale_at(p.sb, col, k);
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = row0 + lo + ((r / 2) % 2) * 8;
        const int col = col0 + (lane % 4) * 2 + (r % 2) + (r / 4) * 8;
        if (row < p.m && col < p.n) {
            const float c = p.addend ? float(static_cast<const Out*>(p.addend)[row * p.pitch_c + col]) : 0;
            static_cast<Out*>(p.out)[row * p.pitch_d + col] = Out(accum[r] + c);
        }
    }
}
// Packed per-row K32 scales: one scale-word load covers four MMA steps.
// A lane owns two output rows and four columns for the entire K loop.
__device__ __forceinline__ uint32_t scale_word(Scales s, int row, int kb) {
    return static_cast<const uint32_t*>(s.data)[row * s.row_stride + kb * s.k_stride];
}

__device__ __forceinline__ float exponent_scale(uint32_t word, int byte) {
    const uint32_t e = (word >> (byte * 8)) & 255;
    return __uint_as_float(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : e << 23);
}

__device__ __forceinline__ uint32_t unpack_e2m1(uint16_t packed) {
    // Spread four low nibbles into independent byte lanes.
    uint32_t bits = (uint32_t(packed) | (uint32_t(packed) << 8)) & 0x00ff00ffu;
    bits = (bits | (bits << 4)) & 0x0f0f0f0fu;
    const uint32_t mag = bits & 0x07070707u;
    const uint32_t ge_two = ((mag >> 1) | (mag >> 2)) & 0x01010101u;
    const uint32_t nonzero = (mag | ge_two) & 0x01010101u;
    // E4M3 magnitude is 0 for zero, 0x30 for 0.5, and 0x30+4*mag
    // for codes 2..7. Each result fits its byte, including negative zero.
    const uint32_t magnitude = nonzero * 0x30u + ((mag & (ge_two * 0xffu)) << 2);
    return ((bits & 0x08080808u) << 4) | magnitude;
}

template <bool FP4>
__device__ __forceinline__ uint32_t aligned_fragment(const uint8_t* ptr, int k) {
    if constexpr (FP4) return unpack_e2m1(*reinterpret_cast<const uint16_t*>(ptr + k/2));
    return *reinterpret_cast<const uint32_t*>(ptr + k);
}

// For e in [-32,32], every finite E4M3/E2M1 input times 2^e fits exactly
// in normal BF16 (or zero), and even K < 2^31 cannot overflow a finite dot.
// Other exponents, including UE8M0 special values, retain the K32 path.
__device__ __forceinline__ bool safe_exponent(uint32_t exponent) {
    return exponent >= 95 && exponent <= 159;
}

// The native MX instruction consumes a pair of K32 exponents per uint16.
// Its MN-major plane layout differs from the public four-exponent words.
__device__ void prepare_mx_scales(OperandArgs p, int block) {
    const int lane = threadIdx.x%32, warp = threadIdx.x/32;
    const int row = block*32+lane;
    bool unsafe = false;
    if (row < p.rows) {
        auto dst = static_cast<uint16_t*>(p.output)+row;
        for (int word=warp; word<p.k/128; word+=4) {
            const uint32_t x = scale_word(p.sf,row,word);
            dst[int64_t(word*2)*p.rows] = uint16_t(x);
            dst[int64_t(word*2+1)*p.rows] = uint16_t(x >> 16);
            #pragma unroll
            for (int j=0; j<4; ++j) unsafe |= !safe_exponent((x >> (j*8)) & 255u);
        }
    }
    __shared__ uint32_t bad[4];
    const uint32_t mask = __ballot_sync(0xffffffff,unsafe);
    if (!lane) bad[warp] = mask;
    __syncthreads();
    if (!warp && row < p.rows) p.unsafe_rows[row] = ((bad[0]|bad[1]|bad[2]|bad[3]) >> lane) & 1;
}

// The BF16 magnitudes of E2M1 codes 2..7 are 0x3f00 + 64*code.
// Code 1 is 0.5, while both signed zeroes retain their sign. The scale
// changes just the exponent. Compute two independent halfwords at once.
__device__ __forceinline__ uint32_t scaled_e2m1_pair(uint32_t byte, uint32_t exponent) {
    const uint32_t pair = (byte & 0xfu) | ((byte & 0xf0u) << 12);
    const uint32_t mag = pair & 0x00070007u;
    const uint32_t ge_two = ((mag >> 1) | (mag >> 2)) & 0x00010001u;
    const uint32_t nonzero = (mag | ge_two) & 0x00010001u;
    const uint32_t base = ((exponent-1u) << 7) * 0x00010001u;
    const uint32_t scaled = base + ((mag & (ge_two*0xffffu)) << 6);
    return ((pair & 0x00080008u) << 12) | (scaled & (nonzero*0xffffu));
}

// Each warp writes a contiguous BF16 row. Eight values per lane match a
// 16-byte output vector and the segmented operand's 256-element payload.
template <bool FP4, bool Segmented>
__device__ void expand_scaled_operand(OperandArgs p, int block) {
    const int lane = threadIdx.x % 32;
    const int row = block*(blockDim.x/32) + threadIdx.x/32;
    if (row >= p.rows) return;
    using BVec = cutlass::AlignedArray<uint32_t,4,16>;
    auto dst = static_cast<BVec*>(p.output) + int64_t(row)*(p.k/8);
    const auto src = p.data + row*p.pitch;
    bool unsafe = false;
    for (int k=lane*8; k<p.k; k+=256) {
        const int64_t physical_k = Segmented ? int64_t(k/256)*384 + k%256 : k;
        const uint32_t word = scale_word(p.sf,row,k/128);
        const uint32_t exponent = (word >> ((k/32%4)*8)) & 255u;
        unsafe |= !safe_exponent(exponent);
        BVec result;
        if constexpr (FP4) {
            const auto x = *reinterpret_cast<const uint32_t*>(src+physical_k/2);
            #pragma unroll
            for (int i=0; i<4; ++i) result[i] = scaled_e2m1_pair(x >> (i*8),exponent);
        } else {
            const auto x = *reinterpret_cast<const uint2*>(src+physical_k);
            const uint32_t words[2] = {x.x,x.y};
            const float factor = __uint_as_float(exponent << 23);
            #pragma unroll
            for (int i=0; i<4; ++i) {
                const auto pair = uint16_t(words[i/2] >> (16*(i%2)));
                const __half2 h = static_cast<__half2>(__hg_cvt_fp8x2_to_halfraw2(pair,__HG_E4M3));
                const float2 f = __half22float2(h);
                result[i] = uint32_t(BF16(f.x*factor).raw()) | (uint32_t(BF16(f.y*factor).raw()) << 16);
            }
        }
        dst[k/8] = result;
    }
    const bool any = __any_sync(0xffffffff,unsafe);
    if (!lane) p.unsafe_rows[row] = any;
}

// A CTA owns rows of exactly one operand. Both input conversions share one launch.
template <bool NativeMX, bool A4, bool B4, bool Segmented>
__device__ void prepare_operands(PrepareArgs p) {
    const int block = int(blockIdx.x);
    if constexpr (NativeMX) {
        if (block < p.blocks_a) prepare_mx_scales(p.a,block);
        else prepare_mx_scales(p.b,block-p.blocks_a);
    } else {
        if (block < p.blocks_a) expand_scaled_operand<A4,Segmented>(p.a,block);
        else expand_scaled_operand<B4,false>(p.b,block-p.blocks_a);
    }
}

template <bool Segmented, bool A4, bool B4, typename Out>
__device__ void packed_gemm(BlockArgs p) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tile_n = (blockIdx.x * 4 + warp) * 16;
    if (tile_n >= p.n) return;
    const int k_lane = (lane % 4) * 4;
    const int row = blockIdx.y * 16 + lane / 4;
    const int col = tile_n + (lane % 4) * 2;
    const int ar[] = {min(row,p.m-1),min(row+8,p.m-1)};
    const auto a0 = p.a + p.pitch_a * ar[0], a1 = p.a + p.pitch_a * ar[1];
    const auto b0 = p.b + p.pitch_b * (tile_n+lane/4), b1 = b0 + 8*p.pitch_b;
    float accum[8] = {};
    for (int kb = 0; kb < p.k/128; ++kb) {
        const uint32_t sa[] = {scale_word(p.sa,ar[0],kb),scale_word(p.sa,ar[1],kb)};
        const uint32_t sb[] = {scale_word(p.sb,col,kb),scale_word(p.sb,col+1,kb),
                               scale_word(p.sb,col+8,kb),scale_word(p.sb,col+9,kb)};
        const int64_t ak = Segmented ? int64_t(kb/2)*384 + (kb%2)*128 : kb*128;
        const auto ax = a0 + ak/(A4 ? 2 : 1), ay = a1 + ak/(A4 ? 2 : 1);
        const auto bx = b0 + kb*(B4 ? 64 : 128), by = b1 + kb*(B4 ? 64 : 128);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = j*32 + k_lane;
            float frag[8];
            cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                frag[0],frag[1],frag[2],frag[3],frag[4],frag[5],frag[6],frag[7],
                aligned_fragment<A4>(ax,k),aligned_fragment<A4>(ay,k),
                aligned_fragment<A4>(ax,k+16),aligned_fragment<A4>(ay,k+16),
                aligned_fragment<B4>(bx,k),aligned_fragment<B4>(bx,k+16),
                aligned_fragment<B4>(by,k),aligned_fragment<B4>(by,k+16),
                0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                accum[r] += (frag[r] * exponent_scale(sa[(r/2)%2],j)) *
                            exponent_scale(sb[(r/4)*2 + r%2],j);
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int m = row + (r/2%2)*8, n = col + (r/4)*8 + r%2;
        if (m < p.m) {
            float sum = accum[r];
            if (p.addend) sum += float(static_cast<const Out*>(p.addend)[m*p.pitch_c+n]);
            static_cast<Out*>(p.out)[m*p.pitch_d+n] = Out(sum);
        }
    }
}

// Each warp covers K128 chunks of the same 16 output columns. Only one
// MMA row is live. FP4 masks each K32 half separately. A lane carries
// exponent pairs for B rows lane/4 and lane/4+8.
template <bool Segmented, bool A4, bool B4, typename Out>
__device__ void single_row_gemm(BlockArgs p) {
    constexpr int warps = 4;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int n0 = blockIdx.x*16, row_b = n0+lane/4;
    const auto b0 = p.b + row_b*p.pitch_b;
    const auto b1 = b0 + 8*p.pitch_b;
    const int col = n0+(lane%4)*2;
    float accum[8] = {};
    for (int kb=warp; kb<p.k/128; kb+=warps) {
        const int64_t ka = Segmented ? int64_t(kb/2)*384+kb%2*128 : kb*128;
        const auto a = p.a + ka/(A4 ? 2 : 1);
        const auto x = b0 + kb*(B4 ? 64 : 128), y = b1 + kb*(B4 ? 64 : 128);
        const uint32_t sa = scale_word(p.sa,0,kb);
        if constexpr (A4 && B4) {
            const uint32_t sb0 = scale_word(p.sb,row_b,kb), sb1 = scale_word(p.sb,row_b+8,kb);
            bool unsafe = false;
            #pragma unroll
            for (int j=0;j<4;++j)
                unsafe |= !safe_exponent((sa>>(8*j))&255) || !safe_exponent((sb0>>(8*j))&255) ||
                          !safe_exponent((sb1>>(8*j))&255);
            if (!__any_sync(0xffffffff,unsafe)) {
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    const int k=h*32+(lane%4)*4;
                    const uint32_t aa=*reinterpret_cast<const uint32_t*>(a+k);
                    const uint32_t ab=*reinterpret_cast<const uint32_t*>(a+k+16);
                    const uint32_t ae=(sa>>(16*h))&0xffff;
                    const uint32_t be=((sb0>>(16*h))&0xffff)|((sb1>>(16*h))<<16);
                    cute::K32ScaledFP4Mma::fma(
                        accum[0],accum[1],accum[2],accum[3],accum[4],accum[5],accum[6],accum[7],
                        aa,aa,ab,ab,*reinterpret_cast<const uint32_t*>(x+k),
                        *reinterpret_cast<const uint32_t*>(x+k+16),*reinterpret_cast<const uint32_t*>(y+k),
                        *reinterpret_cast<const uint32_t*>(y+k+16),
                        accum[0],accum[1],accum[2],accum[3],accum[4],accum[5],accum[6],accum[7],
                        ae|(ae<<16),be,0u,0u);
                }
                continue;
            }
        }
        const uint32_t sb[4]={scale_word(p.sb,col,kb),scale_word(p.sb,col+1,kb),
                               scale_word(p.sb,col+8,kb),scale_word(p.sb,col+9,kb)};
        #pragma unroll
        for (int j=0;j<4;++j) {
            const int k=j*32+(lane%4)*4;
            const auto aa=aligned_fragment<A4>(a,k), ab=aligned_fragment<A4>(a,k+16);
            float v[8];
            cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],aa,aa,ab,ab,
                aligned_fragment<B4>(x,k),aligned_fragment<B4>(x,k+16),
                aligned_fragment<B4>(y,k),aligned_fragment<B4>(y,k+16),0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
            #pragma unroll
            for (int i=0;i<4;++i) {
                const int index=(i/2)*4+i%2;
                accum[index]+=(v[index]*exponent_scale(sa,j))*exponent_scale(sb[i],j);
            }
        }
    }
    __shared__ float partial[warps][16];
    if (lane<4) {
        #pragma unroll
        for (int i=0;i<4;++i) partial[warp][lane*2+i/2*8+i%2]=accum[i/2*4+i%2];
    }
    __syncthreads();
    if (threadIdx.x<16) {
        const int i=threadIdx.x;
        float sum=(partial[0][i]+partial[1][i])+(partial[2][i]+partial[3][i]);
        if (p.addend) sum+=float(static_cast<const Out*>(p.addend)[n0+i]);
        static_cast<Out*>(p.out)[n0+i]=Out(sum);
    }
}
// Stage a 64x128 logical tile using 16 E4M3 or 8 E2M1 bytes per load.
// Four padding words disperse the row accesses of an MMA over shared banks.
using Words4 = cutlass::AlignedArray<uint32_t,4,16>;
using Words2 = cutlass::AlignedArray<uint32_t,2,8>;
template <bool FP4>
__device__ void stage_tile(const uint8_t* data, int64_t pitch, int first, int rows,
                           int64_t k0, uint32_t (&tile)[64][36]) {
    #pragma unroll
    for (int s=threadIdx.x; s<64*8; s+=128) {
        const int r=s/8, chunk=s%8;
        Words4 expanded{};
        if (first+r < rows) {
            const auto ptr = data + (first+r)*pitch + (k0+chunk*16)/(FP4 ? 2 : 1);
            if constexpr (FP4) {
                const auto raw = *reinterpret_cast<const Words2*>(ptr);
                #pragma unroll
                for (int i=0; i<4; ++i) expanded[i] = unpack_e2m1(raw[i/2] >> (16*(i%2)));
            } else {
                expanded = *reinterpret_cast<const Words4*>(ptr);
            }
        }
        *reinterpret_cast<Words4*>(&tile[r][chunk*4]) = expanded;
    }
}

template <bool Segmented, bool A4, bool B4, typename Out>
__device__ void compute_tile(BlockArgs p, int m0, int n0) {
    __shared__ __align__(16) uint32_t atile[64][36], btile[64][36];
    __shared__ uint32_t ascale[64], bscale[64];
    const int tid=threadIdx.x, warp=tid/32, lane=tid%32;
    const int wm=warp/2*32, wn=warp%2*32;
    const int rm=wm+lane/4, cn=wn+(lane%4)*2;
    float acc[2][2][8] = {};
    for (int kb=0; kb<p.k/128; ++kb) {
        const int64_t ak = Segmented ? int64_t(kb/2)*384 + kb%2*128 : kb*128;
        stage_tile<A4>(p.a,p.pitch_a,m0,p.m,ak,atile);
        stage_tile<B4>(p.b,p.pitch_b,n0,p.n,kb*128,btile);
        if (tid<64) ascale[tid] = m0+tid<p.m ? scale_word(p.sa,m0+tid,kb) : 0x7f7f7f7fu;
        else bscale[tid-64] = scale_word(p.sb,n0+tid-64,kb);
        __syncthreads();
        uint32_t aw[2][2], bw[2][4];
        #pragma unroll
        for (int i=0; i<2; ++i) {
            #pragma unroll
            for (int j=0; j<2; ++j) aw[i][j] = ascale[rm+i*16+j*8];
            #pragma unroll
            for (int j=0; j<4; ++j) bw[i][j] = bscale[cn+i*16+(j/2)*8+j%2];
        }
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const int kk=j*8+lane%4;
            uint32_t a[2][4], b[2][4];
            #pragma unroll
            for (int tile=0; tile<2; ++tile) {
                #pragma unroll
                for (int r=0; r<4; ++r) {
                    a[tile][r] = atile[rm+tile*16+(r%2)*8][kk+(r/2)*4];
                    b[tile][r] = btile[wn+lane/4+tile*16+(r/2)*8][kk+(r%2)*4];
                }
            }
            #pragma unroll
            for (int mi=0; mi<2; ++mi) {
                #pragma unroll
                for (int ni=0; ni<2; ++ni) {
                    float v[8];
                    cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                        v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
                        a[mi][0],a[mi][1],a[mi][2],a[mi][3],b[ni][0],b[ni][1],b[ni][2],b[ni][3],
                        0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
                    #pragma unroll
                    for (int r=0; r<8; ++r)
                        acc[mi][ni][r] += (v[r]*exponent_scale(aw[mi][r/2%2],j)) *
                                         exponent_scale(bw[ni][r/4*2+r%2],j);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mi=0; mi<2; ++mi) {
        #pragma unroll
        for (int ni=0; ni<2; ++ni) {
            #pragma unroll
            for (int r=0; r<8; ++r) {
                const int m=m0+rm+mi*16+r/2%2*8, n=n0+cn+ni*16+r/4*8+r%2;
                if (m<p.m) {
                    float value=acc[mi][ni][r];
                    if (p.addend) value += float(static_cast<const Out*>(p.addend)[m*p.pitch_c+n]);
                    static_cast<Out*>(p.out)[m*p.pitch_d+n] = Out(value);
                }
            }
        }
    }
}

template <bool Segmented, bool A4, bool B4, typename Out>
__device__ void tiled_gemm(BlockArgs p) {
    compute_tile<Segmented,A4,B4,Out>(p,blockIdx.y*64,blockIdx.x*64);
}

// Four row flags per thread cover eight adjacent M tiles in one CTA.
// Ordinary strips exit after one vote. Each exceptional tile has one writer.
template <bool Segmented, bool A4, bool B4, typename Out>
__device__ void repair_scaled_tiles(BlockArgs p) {
    constexpr int rows_per_strip = 512;
    const int first = blockIdx.y*rows_per_strip, n0 = blockIdx.x*64;
    const int end = min(first+rows_per_strip,p.m), tid = threadIdx.x;
    const bool unsafe_b = tid<64 && p.unsafe_b[n0+tid];
    bool unsafe = unsafe_b;
    for (int m=first+tid; m<end; m+=128) unsafe |= p.unsafe_a[m] != 0;
    if (!__syncthreads_or(unsafe)) return;
    for (int m0=first; m0<end; m0+=64) {
        if (__syncthreads_or(unsafe_b || (tid<64 && m0+tid<end && p.unsafe_a[m0+tid])))
            compute_tile<Segmented,A4,B4,Out>(p,m0,n0);
    }
}
}  // namespace deep_gemm::dense_fused
