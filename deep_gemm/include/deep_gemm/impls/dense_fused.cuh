#pragma once
#include <cutlass/bfloat16.h>
#include <cutlass/array.h>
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

// Four adjacent channels form one coalesced vector. In the norm kernel
// each warp owns one row, so the RMS reduction needs no shared memory.
using BF16x4 = cutlass::AlignedArray<BF16,4,8>;
using F32x4 = cutlass::AlignedArray<float,4,16>;

template <bool Bias>
__device__ void warp_norm(RowArgs p) {
    const int lane = threadIdx.x % 32;
    const int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
    const int64_t start = row * 256;
    BF16x4 saved[8];
    float ss = 0;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        const int col = j*32 + lane;
        const auto z = reinterpret_cast<const F32x4*>(p.product)[start+col];
        const auto residual = static_cast<const BF16x4*>(p.residual)[start+col];
        BF16x4 b;
        if constexpr (Bias) b = static_cast<const BF16x4*>(p.bias)[col];
        #pragma unroll
        for (int v=0; v<4; ++v) {
            float x = z[v];
            if constexpr (Bias) x += float(b[v]);
            saved[j][v] = BF16(x + float(residual[v]));
            ss = fmaf(float(saved[j][v]),float(saved[j][v]),ss);
        }
        static_cast<BF16x4*>(p.residual)[start+col] = saved[j];
    }
    #pragma unroll
    for (int delta=16; delta; delta/=2) ss += __shfl_xor_sync(0xffffffff,ss,delta);
    const float inv = rsqrtf(ss/1024.f+1e-6f);
    #pragma unroll
    for (int j=0; j<8; ++j) {
        const int col = j*32 + lane;
        const auto g = static_cast<const BF16x4*>(p.gamma)[col];
        BF16x4 out;
        #pragma unroll
        for (int v=0; v<4; ++v) out[v] = BF16((float(saved[j][v])*float(g[v])) * inv);
        static_cast<BF16x4*>(p.out)[start+col] = out;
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

template <bool FP4>
__device__ __forceinline__ uint32_t aligned_fragment(const uint8_t* ptr, int k) {
    if constexpr (!FP4) {
        return *reinterpret_cast<const uint32_t*>(ptr + k);
    } else {
        const uint32_t bits = *reinterpret_cast<const uint16_t*>(ptr + k / 2);
        uint32_t reg = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = (bits >> (4*i)) & 15;
            const uint32_t lut = (v & 4) ? 0x4c484440u : 0x3c383000u;
            reg |= (((lut >> (8*(v & 3))) & 255) | ((v & 8) << 4)) << (8*i);
        }
        return reg;
    }
}

template <bool Segmented, bool A4, bool B4, typename Out, bool SplitK>
__device__ void packed_gemm(BlockArgs p) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tile_n = (SplitK ? blockIdx.x : blockIdx.x * 4 + warp) * 16;
    if (tile_n >= p.n) return;  // uniform over the CTA when reducing K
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
        // Used only for one output row. Four warps span K; only four lanes
        // per warp own valid columns of row zero.
        __shared__ float partial[4][16];
        if (lane < 4) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                partial[warp][lane*2+(i/2)*8+i%2] = accum[(i/2)*4+i%2];
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            const int n = tile_n + threadIdx.x;
            float sum = (partial[0][threadIdx.x]+partial[1][threadIdx.x]) +
                        (partial[2][threadIdx.x]+partial[3][threadIdx.x]);
            if (p.addend) sum += float(static_cast<const Out*>(p.addend)[n]);
            static_cast<Out*>(p.out)[n] = Out(sum);
        }
    } else {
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
}
}  // namespace deep_gemm::dense_fused
