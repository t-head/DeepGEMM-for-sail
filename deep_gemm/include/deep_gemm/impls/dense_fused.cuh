#pragma once
#include <cutlass/bfloat16.h>
#include <cutlass/array.h>
#include <hggc_fp8.h>
#include <deep_gemm/mma/k32_scaled_fp4.cuh>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <cute/arch/mma_ppu0015.hpp>
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {
using BF16 = cutlass::bfloat16_t;

// A 2x2 patch fits in two 32-bit reads. Exchange its BF16 halves in
// registers, then transpose whole words through two bank-padded planes.
// Four words per packet give a 16-byte load/store when both pitches allow it.
template <int Words>
__device__ void transpose_bf16_pairs(RepackArgs p) {
    static_assert(Words == 1 || Words == 4);
    using Packet = cutlass::AlignedArray<uint32_t, Words, 4 * Words>;
    constexpr int groups = 32 / Words;
    __shared__ uint32_t even[32][33], odd[32][33];
    const auto input = reinterpret_cast<const Packet*>(p.input);
    auto output = reinterpret_cast<Packet*>(p.output);
    const int k0 = int(blockIdx.x) * 64;
    for (int64_t r0 = int64_t(blockIdx.y) * 64; r0 < p.rows; r0 += int64_t(gridDim.y) * 64) {
        #pragma unroll
        for (int j = 0; j < 32 * groups / 256; ++j) {
            const int i = threadIdx.x + j * 256, kp = i / groups, rg = i % groups;
            Packet lo{}, hi{};
            if (k0 + 2 * kp < p.k && r0 + 2 * Words * rg < p.rows) {
                const int pitch = p.rows / (2 * Words);
                const int64_t index = int64_t(k0 + 2 * kp) * pitch + r0 / (2 * Words) + rg;
                lo = input[index];
                hi = input[index + pitch];
            }
            #pragma unroll
            for (int w = 0; w < Words; ++w) {
                even[kp][rg * Words + w] = (lo[w] & 0xffffu) | (hi[w] << 16);
                odd[kp][rg * Words + w] = (lo[w] >> 16) | (hi[w] & 0xffff0000u);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 32 * groups / 256; ++j) {
            const int i = threadIdx.x + j * 256, rp = i / groups, kg = i % groups;
            if (r0 + 2 * rp < p.rows && k0 + 2 * Words * kg < p.k) {
                Packet lo, hi;
                #pragma unroll
                for (int w = 0; w < Words; ++w) {
                    lo[w] = even[kg * Words + w][rp];
                    hi[w] = odd[kg * Words + w][rp];
                }
                const int pitch = p.k / (2 * Words);
                const int64_t index = (r0 + 2 * rp) * pitch + k0 / (2 * Words) + kg;
                output[index] = lo;
                output[index + pitch] = hi;
            }
        }
        __syncthreads();
    }
}

// Reorder a 64x64 tile by moving full 32-bit words in both directions.
// Each input word contains eight E2M1 rows or four E4M3 rows at one K.
// Each output word contains the same number of K values at one row.
template <bool FP4>
__device__ void transpose_mn_words(RepackArgs p) {
    constexpr int bits = FP4 ? 4 : 8, lanes = 32/bits, groups = 64/lanes;
    constexpr uint32_t mask = (1u << bits)-1;
    __shared__ uint32_t words[64][groups+1];
    const int k0 = int(blockIdx.x)*64;
    for (int64_t r0=int64_t(blockIdx.y)*64; r0<p.rows; r0+=int64_t(gridDim.y)*64) {
        #pragma unroll
        for (int j=0; j<64*groups/256; ++j) {
            const int i=threadIdx.x+j*256, k=i/groups, g=i%groups;
            words[k][g] = k0+k<p.k && r0+lanes*g<p.rows ?
                reinterpret_cast<const uint32_t*>(p.input)[int64_t(k0+k)*(p.rows/lanes)+r0/lanes+g] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int j=0; j<64*groups/256; ++j) {
            const int i=threadIdx.x+j*256, r=i/groups, k=(i%groups)*lanes;
            if (r0+r<p.rows && k0+k<p.k) {
                uint32_t out=0;
                #pragma unroll
                for (int v=0; v<lanes; ++v)
                    out |= ((words[k+v][r/lanes] >> ((r%lanes)*bits)) & mask) << (v*bits);
                reinterpret_cast<uint32_t*>(p.output)[(r0+r)*(p.k/lanes)+(k0+k)/lanes] = out;
            }
        }
        __syncthreads();
    }
}

// 64 logical rows by 64 K elements. Adjacent lanes first read adjacent row
// pairs, then write adjacent K pairs after exchanging nibbles in shared memory.
__device__ void repack_mn_e2m1(RepackArgs p) {
    __shared__ uint8_t tile[64][33];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int k0 = int(blockIdx.x)*64;
    for (int64_t row0=int64_t(blockIdx.y)*64; row0<p.rows; row0+=int64_t(gridDim.y)*64) {
        for (int i=warp; i<64; i+=8) {
            const int64_t row_pair=row0/2+lane;
            tile[i][lane] = k0+i<p.k && row_pair<p.rows/2
                          ? p.input[int64_t(k0+i)*(p.rows/2)+row_pair] : 0;
        }
        __syncthreads();
        for (int i=warp; i<64 && row0+i<p.rows; i+=8) {
            if (k0+2*lane<p.k) {
                const int shift=(i%2)*4;
                const auto lo=tile[2*lane][i/2] >> shift;
                const auto hi=tile[2*lane+1][i/2] >> shift;
                p.output[(row0+i)*(p.k/2)+k0/2+lane] = (lo & 15) | (hi << 4);
            }
        }
        __syncthreads();
    }
}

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
template <bool Aligned>
__device__ __forceinline__ BF16x4 load_row_vec(const void* data, int64_t index) {
    if constexpr (Aligned) return static_cast<const BF16x4*>(data)[index];
    BF16x4 v;
    #pragma unroll
    for (int i=0; i<4; ++i) v[i] = static_cast<const BF16*>(data)[4*index+i];
    return v;
}

template <bool Aligned>
__device__ __forceinline__ void store_row_vec(void* data, int64_t index, const BF16x4& v) {
    if constexpr (Aligned) {
        static_cast<BF16x4*>(data)[index] = v;
    } else {
        #pragma unroll
        for (int i=0; i<4; ++i) static_cast<BF16*>(data)[4*index+i] = v[i];
    }
}

template <bool AddProjection, bool Bias, bool Aligned=true>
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
        x[j] = load_row_vec<Aligned>(p.residual,base+col);
        if constexpr (AddProjection) {
            auto z = reinterpret_cast<const F32x4*>(p.product)[base+col];
            if constexpr (Bias) {
                const auto b = load_row_vec<Aligned>(p.bias,col);
                #pragma unroll
                for (int v=0; v<4; ++v) z[v] += float(b[v]);
            }
            #pragma unroll
            for (int v=0; v<4; ++v) x[j][v] = BF16(z[v]+float(x[j][v]));
            store_row_vec<Aligned>(p.residual,base+col,x[j]);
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
        const auto g = load_row_vec<Aligned>(p.gamma,tid+j*threads);
        BF16x4 out;
        #pragma unroll
        for (int v=0; v<4; ++v) out[v] = BF16((float(x[j][v])*float(g[v]))*inv);
        store_row_vec<Aligned>(p.out,base+tid+j*threads,out);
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

template <bool Preparing=false>
__device__ float scale_at(Scales s, int row, int k) {
    // The preparation warp visits adjacent K values in public groups of 32 or 128.
    const int group = Preparing ? k >> (s.gran_k == 32 ? 5 : 7) : k / s.gran_k;
    int row_group = row / s.gran_rows;
    if constexpr (Preparing) {
        if (s.gran_rows == 1) row_group = row;
        else if (s.gran_rows == 128) row_group = row >> 7;
    }
    const auto offset = int64_t(row_group) * s.row_stride;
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
__device__ void block_gemm(BlockArgs p, int row0 = -1, int col_base = -1) {
    const int lane = threadIdx.x % 32;
    if (row0 < 0) row0 = blockIdx.y * 16;
    const int col0 = (col_base < 0 ? int(blockIdx.x)*64 : col_base) + threadIdx.x/32*16;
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
    // Magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 as exact E4M3 bytes.
    // One permute looks up four magnitudes; the other extracts four signs.
    const uint32_t magnitude = __byte_perm(0x3c383000u,0x4c484440u,packed & 0x7777u);
    const uint32_t sign = __byte_perm(0,0x80808080u,(packed >> 1) & 0x4444u);
    return magnitude | sign;
}

template <bool FP4>
__device__ __forceinline__ uint32_t aligned_fragment(const uint8_t* ptr, int k) {
    if constexpr (FP4) return unpack_e2m1(*reinterpret_cast<const uint16_t*>(ptr + k/2));
    return *reinterpret_cast<const uint32_t*>(ptr + k);
}

// Guarantee each nonzero scaled operand is at least 2^-63 and below
// 2^floor((127-ceil(log2(K)))/2). Any K-term dot then has normal FP32
// products and an absolute sum below 2^127. E2M1 ranges from 2^-1 to
// 6 (<2^3), E4M3 from 2^-9 to 448 (<2^9). Both operands can use this
// per-format bound independently, including in a mixed-precision dot.
template <bool FP4>
struct SafeScaleRange {
    static constexpr uint32_t min_code = FP4 ? 65 : 73;
    uint32_t span;

    __device__ explicit SafeScaleRange(int k) {
        const int ceil_log2_k = 32 - __clz(static_cast<uint32_t>(k - 1));
        const int max_exponent = (127 - ceil_log2_k) / 2 - (FP4 ? 3 : 9);
        span = 127 + max_exponent - min_code;
    }
    __device__ __forceinline__ bool contains(uint32_t code) const {
        return code - min_code <= span;
    }
};

// A warp reads an 8-row x 4-word packed scale tile. Eight adjacent lanes
// each read one four-byte row word, forming a contiguous 32-byte sector.
// One shuffle transposes the packed words before four-way exponent expansion;
// each output lane writes sixteen contiguous bytes. CheckReuse=false needs
// no TSM or CTA barrier. CheckReuse=true adds one CTA vote after the scan.
template<bool CheckReuse>
__device__ void prepare_segmented_k32_scales(K32ScalesArgs p) {
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,ba=(p.m+31)/32;
    const bool left=int(blockIdx.x)<ba;
    const int row0=(left?int(blockIdx.x):int(blockIdx.x)-ba)*32;
    const int rows=left?p.m:p.n,groups=p.k/32;
    const Scales sf=left?p.sa:p.sb;
    using V=cutlass::AlignedArray<float,4,16>;
    bool safe=true;
    #pragma unroll
    for(int tile=0;tile<4;++tile) {
        if(left) {
            const int row=row0+lane,word=int(blockIdx.y)*16+tile*4+warp;
            if(row<rows && word<p.k/128) {
                const uint32_t q=scale_word(sf,row,word);
                #pragma unroll
                for(int j=0;j<4;++j) {
                    if constexpr(CheckReuse) safe &= (((q>>(8*j))&255u)-73u)<=104u;
                    p.scale_a[int64_t(word*4+j)*p.aligned_m+row]=exponent_scale(q,j);
                }
            }
        } else {
            const int inrow=row0+warp*8+lane%8,inword=int(blockIdx.y)*16+tile*4+lane/8;
            uint32_t q=0;
            if(inrow<rows && inword<p.k/128) {
                q=scale_word(sf,inrow,inword);
                // Validate equality on current tensor values, not shape or
                // quantizer provenance. Any unequal row retains original math.
                if constexpr(CheckReuse) safe &= q==scale_word(sf,row0,inword);
            }
            // All lanes participate, including zero-filled tail words.
            q=__shfl_sync(0xffffffffu,q,(lane%4)*8+lane/4);
            const int row=row0+warp*8+lane/4,word=int(blockIdx.y)*16+tile*4+lane%4;
            if(row<rows && word<p.k/128) {
                V v;
                #pragma unroll
                for(int j=0;j<4;++j) {
                    if constexpr(CheckReuse) safe &= (((q>>(8*j))&255u)-73u)<=104u;
                    v[j]=exponent_scale(q,j);
                }
                *reinterpret_cast<V*>(p.scale_b+int64_t(row)*groups+word*4)=v;
            }
        }
    }
    if constexpr(CheckReuse) {
        const int unsafe=__syncthreads_or(!safe);
        if (threadIdx.x==0) {
            auto flags=reinterpret_cast<uint32_t*>(p.scale_a+int64_t(groups)*p.aligned_m);
            flags[int64_t(blockIdx.x)*gridDim.y+blockIdx.y]=uint32_t(unsafe);
        }
    }
}

// Each warp writes a contiguous BF16 row. Eight values per lane match a
// 16-byte output vector and the segmented operand's 256-element payload.
template <bool FP4, bool Segmented, bool General>
__device__ void expand_scaled_operand(OperandArgs p, int block) {
    const SafeScaleRange<FP4> range(p.k);
    const int lane = threadIdx.x % 32;
    const int row = block*(blockDim.x/32) + threadIdx.x/32;
    if (row >= p.rows) return;
    using BVec = cutlass::AlignedArray<uint32_t,4,16>;
    auto dst = static_cast<BVec*>(p.output) + int64_t(row)*(p.k/8);
    const auto src = p.data + row*p.pitch;
    bool unsafe = false;
    for (int k=lane*8; k<p.k; k+=256) {
        const int64_t physical_k = Segmented ? int64_t(k/256)*384 + k%256 : k;
        float factor;
        if constexpr (General) {
            factor = scale_at<true>(p.sf,row,k);
            const uint32_t bits = __float_as_uint(factor);
            // Positive powers of two in the proven interval preserve every input bit.
            unsafe |= (bits & 0x807fffffu) != 0 || !range.contains(bits >> 23);
        } else {
            const uint32_t word = scale_word(p.sf,row,k/128);
            const uint32_t exponent = (word >> ((k/32%4)*8)) & 255u;
            unsafe |= !range.contains(exponent);
            factor = __uint_as_float(exponent << 23);
        }
        uint32_t words[2];
        if constexpr (FP4) {
            const auto x = *reinterpret_cast<const uint32_t*>(src+physical_k/2);
            words[0] = unpack_e2m1(uint16_t(x));
            words[1] = unpack_e2m1(uint16_t(x >> 16));
        } else {
            const auto x = *reinterpret_cast<const uint2*>(src+physical_k);
            words[0] = x.x;
            words[1] = x.y;
        }
        BVec result;
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const auto pair = uint16_t(words[i/2] >> (16*(i%2)));
            const __half2 h = static_cast<__half2>(__hg_cvt_fp8x2_to_halfraw2(pair,__HG_E4M3));
            const float2 f = __half22float2(h);
            result[i] = uint32_t(BF16(f.x*factor).raw()) | (uint32_t(BF16(f.y*factor).raw()) << 16);
        }
        dst[k/8] = result;
    }
    const bool any = __any_sync(0xffffffff,unsafe);
    if (!lane) p.unsafe_rows[row] = any;
}

// A CTA owns rows of exactly one operand. Both input conversions share one launch.
template <bool A4, bool B4, bool Segmented, bool General=false>
__device__ void prepare_operands(PrepareArgs p) {
    const int block = int(blockIdx.x);
    if (block < p.blocks_a) expand_scaled_operand<A4,Segmented,General>(p.a,block);
    else expand_scaled_operand<B4,false,General>(p.b,block-p.blocks_a);
}

template <bool Segmented, bool A4, bool B4, typename Out, bool SplitK=false, bool RowBias=false>
__device__ void packed_gemm(BlockArgs p) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tile_n = (SplitK ? blockIdx.x : blockIdx.x * 4 + warp) * 16;
    if (tile_n >= p.n) return;
    const int k_lane = (lane % 4) * 4;
    const int row = blockIdx.y * 16 + lane / 4;
    const int col = tile_n + (lane % 4) * 2;
    const int ar[] = {min(row,p.m-1),min(row+8,p.m-1)};
    const auto a0 = p.a + p.pitch_a * ar[0], a1 = p.a + p.pitch_a * ar[1];
    const auto b0 = p.b + p.pitch_b * (tile_n+lane/4), b1 = b0 + 8*p.pitch_b;
    float accum[8] = {};
    for (int kb = SplitK ? warp : 0; kb < p.k/128; kb += SplitK ? 4 : 1) {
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
    if constexpr (SplitK) {
        // Four warps own disjoint K128 slices of one 16x16 output tile.
        // A single CTA reduces in fixed warp order before rounding and bias.
        __shared__ float partial[4][8][32];
        #pragma unroll
        for (int r = 0; r < 8; ++r) partial[warp][r][lane] = accum[r];
        __syncthreads();
        if (warp != 0) return;
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            accum[r] = (partial[0][r][lane] + partial[1][r][lane]) +
                       (partial[2][r][lane] + partial[3][r][lane]);
    }
    // A row bias is shared by both output rows held by this lane. Fetch its
    // four distinct columns before the first store, then reuse the registers.
    // The no-bias and full-C variants retain their original epilogues.
    float row_bias[4];
    if constexpr (RowBias) {
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            row_bias[q] = float(static_cast<const Out*>(p.addend)[col + (q/2)*8 + q%2]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int m = row + (r/2%2)*8, n = col + (r/4)*8 + r%2;
        if (m < p.m) {
            float sum = accum[r];
            if constexpr (RowBias) sum += row_bias[(r/4)*2 + r%2];
            else if (p.addend) sum += float(static_cast<const Out*>(p.addend)[m*p.pitch_c+n]);
            static_cast<Out*>(p.out)[m*p.pitch_d+n] = Out(sum);
        }
    }
}

// Mirror the PPU0015 byte-copy atom's linear mode. Packed FP4 occupies
// half the byte width of FP8. Global pitch is expressed in bytes.
template <int Rows, int Width>
__device__ __forceinline__ void panel_to_tsm(uint8_t* dst, const uint8_t* base, int rows,
                                              int ld, int row, int col) {
    const uint32_t addr=deep_gemm::arch::smem_ptr_to_uint(dst);
    asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b8 "
                 "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;"
                 :: "r"(addr),"l"(base),"r"(ld),"r"(rows),"r"(1),
                    "r"(Width),"r"(Rows),"r"(1),"l"(uint64_t(ld)),"l"(uint64_t(ld)*rows),
                    "r"(col),"r"(row),"r"(0),"r"(Width==128?0:1) : "memory");
}

template<bool Segmented, bool A4, bool B4, typename Out, int Reuse, bool PostMmaCopy>
__device__ void aiu_narrow_gemm(BlockArgs p) {
    static_assert(!PostMmaCopy || Reuse == 1);
    constexpr int ak=A4?64:128,bk=B4?64:128;
    __shared__ __align__(128) uint8_t a[2][16 * Reuse][ak],b[2][64][bk];
    const int warp=threadIdx.x/32,lane=threadIdx.x%32,m0=blockIdx.y*16*Reuse,n0=blockIdx.x*64;
    const int i=lane/4,j=warp*16+2*(lane%4);
    auto issue=[&](int g) {
        const int off=Segmented ? (g/2)*384+(g%2)*128 : g*ak;
        if (warp==0) panel_to_tsm<16 * Reuse,ak>(&a[g%2][0][0],p.a,p.m,p.pitch_a,m0,off);
        if (warp==1) panel_to_tsm<64,bk>(&b[g%2][0][0],p.b,p.n,p.pitch_b,n0,g*bk);
        asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    };
    float acc[Reuse][8]={};
    issue(0);
    for(int g=0;g<p.k/128;++g) {
        asm volatile("ppu.cp.async.wait_all;" ::: "memory");
        __syncthreads();
        // One FP8 output-row tile starts its first MMA before the next
        // panel copy, leaving three K32 groups to overlap that transfer.
        if constexpr (!PostMmaCopy) {
            if(g+1<p.k/128) issue(g+1);
        }
        const uint32_t bs[4]={scale_word(p.sb,n0+j,g),scale_word(p.sb,n0+j+1,g),
                              scale_word(p.sb,n0+j+8,g),scale_word(p.sb,n0+j+9,g)};
        const auto& ar=a[g%2]; const auto& br=b[g%2];
        #pragma unroll
        for(int part=0;part<4;++part) {
            const int k=part*32+4*(lane%4), rB=16*warp+i;
            #pragma unroll
            for(int t=0;t<Reuse;++t) {
                const uint32_t as0 = scale_word(p.sa,min(m0+16*t+i,p.m-1),g);
                const uint32_t as1 = scale_word(p.sa,min(m0+16*t+i+8,p.m-1),g);
                float v[8];
                cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                    v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
                    aligned_fragment<A4>(ar[16 * t + i],k),aligned_fragment<A4>(ar[16 * t + i+8],k),
                    aligned_fragment<A4>(ar[16 * t + i],k+16),aligned_fragment<A4>(ar[16 * t + i+8],k+16),
                    aligned_fragment<B4>(br[rB],k),aligned_fragment<B4>(br[rB],k+16),
                    aligned_fragment<B4>(br[rB+8],k),aligned_fragment<B4>(br[rB+8],k+16),
                    0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
                #pragma unroll
                for(int r=0;r<8;++r)
                    acc[t][r]+=(v[r]*exponent_scale((r / 2) % 2 ? as1 : as0,part))*exponent_scale(bs[(r/4)*2+r%2],part);
            }
            if constexpr (PostMmaCopy) {
                if(part == 0 && g+1<p.k/128) issue(g+1);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<Reuse;++t) {
        #pragma unroll
        for(int r=0;r<8;++r) {
            const int m=m0+16*t+i+(r/2%2)*8,n=n0+j+(r/4)*8+r%2;
            if(m<p.m) {
                float sum=acc[t][r];
                if(p.addend) sum+=float(static_cast<const Out*>(p.addend)[m*p.pitch_c+n]);
                static_cast<Out*>(p.out)[m*p.pitch_d+n]=Out(sum);
            }
        }
    }
}

// A K256 panel covers two K128 halves with one AIU request per operand.
// Segmented A advances 384 physical bytes and skips its 128-byte hole;
// contiguous A advances 256 bytes. Both halve mainloop commits and waits.
template<typename Out, int Reuse, bool Segmented>
__device__ void aiu_k256_segmented_gemm(BlockArgs p) {
    __shared__ __align__(128) uint8_t a[2][16*Reuse][256],b[2][64][256];
    const int warp=threadIdx.x/32,lane=threadIdx.x%32;
    const int m0=blockIdx.y*16*Reuse,n0=blockIdx.x*64;
    const int i=lane/4,j=warp*16+2*(lane%4);
    auto issue=[&](int g) {
        if(warp==0) panel_to_tsm<16*Reuse,256>(&a[g%2][0][0],p.a,p.m,p.pitch_a,m0,
                                                 Segmented ? g*384 : g*256);
        if(warp==1) panel_to_tsm<64,256>(&b[g%2][0][0],p.b,p.n,p.pitch_b,n0,g*256);
        asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    };
    float acc[Reuse][8]={};
    issue(0);
    for(int g=0;g<p.k/256;++g) {
        asm volatile("ppu.cp.async.wait_all;" ::: "memory");
        __syncthreads();
        // Reusing three output row tiles needs the full compute window to
        // overlap the next panel. For one tile, issuing immediately delays
        // the first MMA group on the two copy warps; the measured crossover
        // favors issuing after that first group instead.
        if constexpr (Reuse != 1) {
            if(g+1<p.k/256) issue(g+1);
        }
        const auto& ar=a[g%2];const auto& br=b[g%2];
        #pragma unroll
        for(int half=0;half<2;++half) {
            const int group=2*g+half;
            const uint32_t bs[4]={scale_word(p.sb,n0+j,group),scale_word(p.sb,n0+j+1,group),
                                  scale_word(p.sb,n0+j+8,group),scale_word(p.sb,n0+j+9,group)};
            #pragma unroll
            for(int part=0;part<4;++part) {
                const int k=half*128+part*32+4*(lane%4),rB=16*warp+i;
                #pragma unroll
                for(int t=0;t<Reuse;++t) {
                    const uint32_t as0=scale_word(p.sa,min(m0+16*t+i,p.m-1),group);
                    const uint32_t as1=scale_word(p.sa,min(m0+16*t+i+8,p.m-1),group);
                    float v[8];
                    cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                        v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
                        aligned_fragment<false>(ar[16*t+i],k),aligned_fragment<false>(ar[16*t+i+8],k),
                        aligned_fragment<false>(ar[16*t+i],k+16),aligned_fragment<false>(ar[16*t+i+8],k+16),
                        aligned_fragment<false>(br[rB],k),aligned_fragment<false>(br[rB],k+16),
                        aligned_fragment<false>(br[rB+8],k),aligned_fragment<false>(br[rB+8],k+16),
                        0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
                    #pragma unroll
                    for(int r=0;r<8;++r)
                        acc[t][r]+=(v[r]*exponent_scale((r/2)%2?as1:as0,part))*
                                   exponent_scale(bs[(r/4)*2+r%2],part);
                }
                // The seven remaining K32 groups hide the next 2D copy while
                // the first group reaches the tensor pipe without copy issue.
                if constexpr (Reuse == 1) {
                    if (half == 0 && part == 0 && g+1<p.k/256) issue(g+1);
                }
            }
        }
    }
    #pragma unroll
    for(int t=0;t<Reuse;++t) {
        #pragma unroll
        for(int r=0;r<8;++r) {
            const int m=m0+16*t+i+(r/2%2)*8,n=n0+j+(r/4)*8+r%2;
            if(m<p.m) {
                float sum=acc[t][r];
                if(p.addend) sum+=float(static_cast<const Out*>(p.addend)[m*p.pitch_c+n]);
                static_cast<Out*>(p.out)[m*p.pitch_d+n]=Out(sum);
            }
        }
    }
}

// Packed FP4 K32 products use native TC02 with one AIU-staged K128 panel.
// Each K32 gets a separate FP32 fragment before the final addend, preserving
// cancellation; exceptional scale codes take the established FP8 decode path.
template<typename Out,int Reuse,bool RowBias=false>
__device__ void aiu_native_fp4_gemm(BlockArgs p) {
    __shared__ __align__(128) uint8_t a[2][16*Reuse][64],b[2][64][64];
    const int warp=threadIdx.x/32,lane=threadIdx.x%32;
    const int m0=blockIdx.y*16*Reuse,n0=blockIdx.x*64;
    const int i=lane/4,j=warp*16+2*(lane%4),rB=16*warp+i;
    auto issue=[&](int g) {
        if(warp==0) panel_to_tsm<16*Reuse,64>(&a[g%2][0][0],p.a,p.m,p.pitch_a,m0,g*64);
        if(warp==1) panel_to_tsm<64,64>(&b[g%2][0][0],p.b,p.n,p.pitch_b,n0,g*64);
        asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    };
    const SafeScaleRange<true> safe_range(p.k);
    float acc[Reuse][8]={};
    issue(0);
    for(int g=0;g<p.k/128;++g) {
        asm volatile("ppu.cp.async.wait_all;" ::: "memory");
        __syncthreads();
        if(g+1<p.k/128) issue(g+1);
        const auto& ar=a[g%2];const auto& br=b[g%2];
        const uint32_t sb0=scale_word(p.sb,n0+rB,g),sb1=scale_word(p.sb,n0+rB+8,g);
        // Match the established FP4 safe range. Outside it, compute the
        // K32 fragments with FP8 decode so overflow, underflow and UE8M0
        // exceptional codes have the same behavior as the original kernel.
        uint32_t a_scales0[Reuse],a_scales1[Reuse];
        #pragma unroll
        for(int t=0;t<Reuse;++t) {
            a_scales0[t]=scale_word(p.sa,min(m0+16*t+i,p.m-1),g);
            a_scales1[t]=scale_word(p.sa,min(m0+16*t+i+8,p.m-1),g);
        }
        bool unsafe=false;
        #pragma unroll
        for(int code=0;code<4;++code) {
            unsafe |= !safe_range.contains((sb0>>(8*code))&255u) ||
                      !safe_range.contains((sb1>>(8*code))&255u);
        }
        #pragma unroll
        for(int t=0;t<Reuse;++t) {
            const uint32_t sa0=a_scales0[t];
            const uint32_t sa1=a_scales1[t];
            #pragma unroll
            for(int code=0;code<4;++code) {
                unsafe |= !safe_range.contains((sa0>>(8*code))&255u) ||
                          !safe_range.contains((sa1>>(8*code))&255u);
            }
        }
        if(__any_sync(0xffffffffu,unsafe)) {
            const uint32_t bs[4]={scale_word(p.sb,n0+j,g),scale_word(p.sb,n0+j+1,g),
                                  scale_word(p.sb,n0+j+8,g),scale_word(p.sb,n0+j+9,g)};
            #pragma unroll
            for(int part=0;part<4;++part) {
                const int k=part*32+4*(lane%4);
                #pragma unroll
                for(int t=0;t<Reuse;++t) {
                    const uint32_t as0=a_scales0[t];
                    const uint32_t as1=a_scales1[t];
                    float v[8];
                    cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                        v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
                        aligned_fragment<true>(ar[16*t+i],k),aligned_fragment<true>(ar[16*t+i+8],k),
                        aligned_fragment<true>(ar[16*t+i],k+16),aligned_fragment<true>(ar[16*t+i+8],k+16),
                        aligned_fragment<true>(br[rB],k),aligned_fragment<true>(br[rB],k+16),
                        aligned_fragment<true>(br[rB+8],k),aligned_fragment<true>(br[rB+8],k+16),
                        0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
                    #pragma unroll
                    for(int r=0;r<8;++r)
                        acc[t][r]+=(v[r]*exponent_scale((r/2%2)?as1:as0,part))*
                                   exponent_scale(bs[(r/4)*2+r%2],part);
                }
            }
            continue;
        }
        #pragma unroll
        for(int half=0;half<2;++half) {
            const int byte=half*32+4*(lane%4);
            const uint32_t bs=((sb0>>(16*half))&0xffffu)|((sb1>>(16*half))<<16);
            const uint32_t b0=*reinterpret_cast<const uint32_t*>(br[rB]+byte);
            const uint32_t b1=*reinterpret_cast<const uint32_t*>(br[rB]+byte+16);
            const uint32_t b2=*reinterpret_cast<const uint32_t*>(br[rB+8]+byte);
            const uint32_t b3=*reinterpret_cast<const uint32_t*>(br[rB+8]+byte+16);
            #pragma unroll
            for(int t=0;t<Reuse;++t) {
                const uint32_t sa0=a_scales0[t];
                const uint32_t sa1=a_scales1[t];
                const uint32_t as=((sa0>>(16*half))&0xffffu)|((sa1>>(16*half))<<16);
                const uint32_t a0=*reinterpret_cast<const uint32_t*>(ar[16*t+i]+byte);
                const uint32_t a1=*reinterpret_cast<const uint32_t*>(ar[16*t+i+8]+byte);
                const uint32_t a2=*reinterpret_cast<const uint32_t*>(ar[16*t+i]+byte+16);
                const uint32_t a3=*reinterpret_cast<const uint32_t*>(ar[16*t+i+8]+byte+16);
                // A K64 tensor accumulator can discard a much smaller K32
                // contribution. Keep one native instruction per K32 and
                // combine the two FP32 fragments before bias is applied.
                const auto broadcast_half=[](uint32_t x) {return (x&0x00ff00ffu)*0x101u;};
                float lo[8],hi[8];
                cute::PPU0015_16x16x64_F32F4F4F32_TN::fma(
                    lo[0],lo[1],lo[2],lo[3],lo[4],lo[5],lo[6],lo[7],
                    a0,a1,0,0,b0,0,b2,0,
                    0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,
                    broadcast_half(as),broadcast_half(bs),0u,0u);
                cute::PPU0015_16x16x64_F32F4F4F32_TN::fma(
                    hi[0],hi[1],hi[2],hi[3],hi[4],hi[5],hi[6],hi[7],
                    0,0,a2,a3,0,b1,0,b3,
                    0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,
                    broadcast_half(as>>8),broadcast_half(bs>>8),0u,0u);
                #pragma unroll
                for(int r=0;r<8;++r)
                    acc[t][r]=__fadd_rn(__fadd_rn(acc[t][r],lo[r]),hi[r]);
            }
        }
    }
    // Each lane owns four distinct output columns. A broadcast bias is the
    // same for both output rows and every reused M tile, so load it once.
    float row_bias[4];
    if constexpr (RowBias) {
        #pragma unroll
        for(int q=0;q<4;++q)
            row_bias[q]=float(static_cast<const Out*>(p.addend)[n0+j+(q/2)*8+q%2]);
    }
    #pragma unroll
    for(int t=0;t<Reuse;++t) {
        #pragma unroll
        for(int r=0;r<8;++r) {
            const int m=m0+16*t+i+(r/2%2)*8,n=n0+j+(r/4)*8+r%2;
            if(m<p.m) {
                float sum=acc[t][r];
                if constexpr (RowBias) sum+=row_bias[(r/4)*2+r%2];
                else if(p.addend) sum+=float(static_cast<const Out*>(p.addend)[m*p.pitch_c+n]);
                static_cast<Out*>(p.out)[m*p.pitch_d+n]=Out(sum);
            }
        }
    }
}

// One warp computes four output columns. Each logical column occupies four
// consecutive MMA columns, one per K32 slice of the same K128 group.
// Four adjacent groups of four lanes therefore fetch a complete 128-byte
// weight row. The diagonal dot products use matching activation slices.
template <bool Segmented, typename Out>
__device__ void striped_gemv(BlockArgs p) {
    const int lane = threadIdx.x % 32;
    const int first_n = blockIdx.x * 16 + (threadIdx.x / 32) * 4;
    const int slice = (lane / 4) % 4;
    const int offset = 32 * slice + 8 * (lane % 4);
    const auto b0 = p.b + (first_n + lane / 16) * p.pitch_b;
    const auto b1 = b0 + 2 * p.pitch_b;
    const int output_row = first_n + (lane % 4) / 2 + 2 * (lane / 16);
    float sum = 0;
    for (int group = 0; group < p.k / 128; ++group) {
        const int64_t ka = Segmented ? int64_t(group / 2) * 384 + (group % 2) * 128 : group * 128;
        const auto a = *reinterpret_cast<const uint2*>(p.a + ka + offset);
        const auto x = *reinterpret_cast<const uint2*>(b0 + group * 128 + offset);
        const auto y = *reinterpret_cast<const uint2*>(b1 + group * 128 + offset);
        const float sa = exponent_scale(scale_word(p.sa, 0, group), slice);
        const float sb = exponent_scale(scale_word(p.sb, output_row, group), slice);
        float v[8];
        cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
            v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
            a.x,a.x,a.y,a.y,x.x,x.y,y.x,y.y,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
        const float near = (slice % 2) ? v[1] : v[0];
        const float far = (slice % 2) ? v[5] : v[4];
        sum += ((lane < 16 ? near : far) * sa) * sb;
    }
    const int n = lane % 4;
    float dot = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int source = (n / 2) * 16 + 4 * t + 2 * (n % 2) + t / 2;
        dot += __shfl_sync(0xffffffffu, sum, source);
    }
    if (lane < 4) {
        if (p.addend) dot += float(static_cast<const Out*>(p.addend)[first_n + n]);
        static_cast<Out*>(p.out)[first_n + n] = Out(dot);
    }
}

// Each warp covers K128 chunks of the same 16 output columns. Only one
// MMA row is live. FP4 masks each K32 half separately. A lane carries
// exponent pairs for B rows lane/4 and lane/4+8.
template <bool Segmented, bool A4, bool B4, typename Out, bool General=false>
__device__ void single_row_gemm(BlockArgs p) {
    if constexpr (!A4 && !B4 && !General) {
        if (((reinterpret_cast<uintptr_t>(p.a) | reinterpret_cast<uintptr_t>(p.b) | p.pitch_b) & 7) == 0) {
            striped_gemv<Segmented,Out>(p);
            return;
        }
    }
    constexpr int warps = 4;
    const SafeScaleRange<true> fp4_range(p.k);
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
        const uint32_t sa = General ? 0 : scale_word(p.sa,0,kb);
        if constexpr (A4 && B4 && !General) {
            const uint32_t sb0 = scale_word(p.sb,row_b,kb), sb1 = scale_word(p.sb,row_b+8,kb);
            bool unsafe = false;
            #pragma unroll
            for (int j=0;j<4;++j)
                unsafe |= !fp4_range.contains((sa>>(8*j))&255) || !fp4_range.contains((sb0>>(8*j))&255) ||
                          !fp4_range.contains((sb1>>(8*j))&255);
            if (!__any_sync(0xffffffff,unsafe)) {
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    const int k=h*32+(lane%4)*4;
                    const uint32_t aa=*reinterpret_cast<const uint32_t*>(a+k);
                    const uint32_t ab=*reinterpret_cast<const uint32_t*>(a+k+16);
                    const uint32_t ae=(sa>>(16*h))&0xffff;
                    const uint32_t be=((sb0>>(16*h))&0xffff)|((sb1>>(16*h))<<16);
                    accumulate_k32_fp4(accum,aa,ab,
                        *reinterpret_cast<const uint32_t*>(x+k),*reinterpret_cast<const uint32_t*>(x+k+16),
                        *reinterpret_cast<const uint32_t*>(y+k),*reinterpret_cast<const uint32_t*>(y+k+16),
                        ae,be);
                }
                continue;
            }
        }
        uint32_t sb[4];
        if constexpr (!General) {
            #pragma unroll
            for (int i=0;i<4;++i) sb[i]=scale_word(p.sb,col+i/2*8+i%2,kb);
        }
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
                const float fa=General ? scale_at(p.sa,0,kb*128+j*32) : exponent_scale(sa,j);
                const float fb=General ? scale_at(p.sb,col+i/2*8+i%2,kb*128+j*32) : exponent_scale(sb[i],j);
                accum[index]+=(v[index]*fa)*fb;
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

// Balance whole 64-row tiles across CTA rows. Ordinary strips exit after
// one vote. Each exceptional tile has one writer, including the tail.
template <bool Segmented, bool A4, bool B4, typename Out, bool General=false>
__device__ void repair_scaled_tiles(BlockArgs p) {
    const int m_tiles = (p.m + 63) / 64;
    const int strips = int(gridDim.y);
    const int rows_per_strip = ((m_tiles + strips - 1) / strips) * 64;
    const int first = blockIdx.y*rows_per_strip, n0 = blockIdx.x*64;
    const int end = min(first+rows_per_strip,p.m), tid = threadIdx.x;
    const bool unsafe_b = tid<64 && p.unsafe_b[n0+tid];
    bool unsafe = unsafe_b;
    for (int m=first+tid; m<end; m+=128) unsafe |= p.unsafe_a[m] != 0;
    if (!__syncthreads_or(unsafe)) return;
    for (int m0=first; m0<end; m0+=64) {
        if (__syncthreads_or(unsafe_b || (tid<64 && m0+tid<end && p.unsafe_a[m0+tid]))) {
            if constexpr (General) {
                for (int row=m0;row<min(m0+64,end);row+=16)
                    block_gemm<Segmented,A4,B4,Out>(p,row,n0);
            } else {
                compute_tile<Segmented,A4,B4,Out>(p,m0,n0);
            }
        }
    }
}
}  // namespace deep_gemm::dense_fused

#include <deep_gemm/impls/segmented_reblock.cuh>
#include <deep_gemm/impls/segmented_split.cuh>

#include <deep_gemm/impls/segmented_repair.cuh>

#include <deep_gemm/impls/segmented_whole_k.cuh>
