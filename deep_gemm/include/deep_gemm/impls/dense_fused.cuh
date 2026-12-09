#pragma once
#include <cutlass/bfloat16.h>
#include <cutlass/array.h>
#include <hggc_fp8.h>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/cute_free/arch/ppu_tc02_copy.cuh>
#include <deep_gemm/cute_free/epilogue/epilogue_traits.cuh>
#include <type_traits>
#include <cute/arch/mma_ppu0015.hpp>
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {
using BF16 = cutlass::bfloat16_t;

// Preprocessing limits adjusted exponents to [114, 140]. E5M2 represents
// each scaled E2M1 value exactly, including signed zero.
__device__ __forceinline__ uint32_t w4a8_e5m2(uint32_t codes, uint32_t low, uint32_t high) {
    const uint32_t magnitude = __byte_perm(low, high, codes & 0x7777u);
    const uint32_t sign = __byte_perm(codes, codes << 4, 0x1504u) & 0x80808080u;
    return magnitude | sign;
}

__device__ __forceinline__ void decode_w4a8_bias(W4A8BiasDecodeArgs p) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < p.m) p.scale_a[idx] = p.row_scale[idx] * p.inv_scale;
    if (idx < p.n) p.scale_b[idx] = 1.f;
    const unsigned groups = p.k / 32;
    const unsigned row = idx / groups;
    if (row >= p.n) return;
    const unsigned group = idx - row * groups;
    // Scales are interleaved in 64-row by 2-group panels.
    const unsigned offset = (row / 64) * (2 * p.k) + (group / 2) * 128 +
                            (row % 8) * 16 + ((row % 64) / 8) * 2 + group % 2;
    const uint32_t delta = (uint32_t(__ldg(p.scales + offset)) - 114u) * 0x04040404u;
    const uint32_t lo = (0x0a080400u + delta) & 0xffffff00u, hi = 0x12100e0cu + delta;
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(p.weights) + idx);
    auto dst = reinterpret_cast<uint4*>(p.decoded) + 2 * idx;
    dst[0] = {w4a8_e5m2(w.x, lo, hi), w4a8_e5m2(w.x >> 16, lo, hi),
              w4a8_e5m2(w.y, lo, hi), w4a8_e5m2(w.y >> 16, lo, hi)};
    dst[1] = {w4a8_e5m2(w.z, lo, hi), w4a8_e5m2(w.z >> 16, lo, hi),
              w4a8_e5m2(w.w, lo, hi), w4a8_e5m2(w.w >> 16, lo, hi)};
}


// The tc02 BF16 MMA consumes pairs of adjacent K elements. A and B use
// opposite register orders for the upper row half and the upper K half.
template <bool IsB>
__device__ __forceinline__ void load_bf16_fragment(const BF16* data, int rows, int k,
    int row_start, int k_start, int lane, uint32_t (&fragment)[4]) {
    constexpr int kHalfTile = 8;
    constexpr int kLanesPerRow = 4;
    const int row_base = row_start + lane / kLanesPerRow;
    const int col_base = k_start + (lane % kLanesPerRow) * 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = row_base + (IsB ? i / 2 : i % 2) * kHalfTile;
        const int col = col_base + (IsB ? i % 2 : i / 2) * kHalfTile;
        fragment[i] = 0;
        if (row < rows) {
            const auto* pair = data + int64_t(row) * k + col;
            fragment[i] = uint32_t(pair[0].raw()) | (uint32_t(pair[1].raw()) << 16);
        }
    }
}

// Reorder a 64x64 tile by moving full 32-bit words in both directions.
// Each input word contains four E4M3 rows at one K.
// Each output word contains the same number of K values at one row.
// Copies the column-contiguous E4M3 matrix in `p.input` to K-contiguous
// `p.output`, preserving its logical shape [p.rows, p.k]. Both dimensions must
// be multiples of four and the buffers word-aligned.
template <bool FP4>
__device__ void transpose_mn_words(RepackArgs p) {
    static_assert(!FP4);
    constexpr int bits = 8, lanes = 4, groups = 64 / lanes;
    constexpr uint32_t mask = (1u << bits) - 1;
    __shared__ uint32_t words[64][groups + 1];
    const int k0 = int(blockIdx.x) * 64;
    for (int64_t r0 = int64_t(blockIdx.y) * 64; r0 < p.rows; r0 += int64_t(gridDim.y) * 64) {
        #pragma unroll
        for (int j = 0; j < 64 * groups / 256; ++j) {
            const int i = threadIdx.x + j * 256, k = i / groups, g = i % groups;
            words[k][g] = k0 + k < p.k && r0 + lanes * g < p.rows ?
                reinterpret_cast<const uint32_t*>(p.input)[int64_t(k0 + k) * (p.rows / lanes) + r0 / lanes + g] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 64 * groups / 256; ++j) {
            const int i = threadIdx.x + j * 256, r = i / groups, k = (i % groups) * lanes;
            if (r0 + r < p.rows && k0 + k < p.k) {
                uint32_t out = 0;
                #pragma unroll
                for (int v = 0; v < lanes; ++v)
                    out |= ((words[k + v][r / lanes] >> ((r % lanes) * bits)) & mask) << (v * bits);
                reinterpret_cast<uint32_t*>(p.output)[(r0 + r) * (p.k / lanes) + (k0 + k) / lanes] = out;
            }
        }
        __syncthreads();
    }
}

// Returns the FP32 multiplier for logical element (`row`, `k`) using the group
// sizes, strides and encoding in `s`.
template <bool Preparing = false>
__device__ float scale_at(Scales s, int row, int k) {
    // Channelwise descriptors have no K index, including on the raw tail path.
    if (!s.packed && s.gran_rows == 1 && s.k_stride == 0)
        return static_cast<const float*>(s.data)[int64_t(row) * s.row_stride];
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

// Returns the four E2M1 nibbles in `packed` as four E4M3 bytes in the same
// element order.
__device__ __forceinline__ uint32_t unpack_e2m1(uint16_t packed) {
    // Magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 as exact E4M3 bytes.
    // One permute looks up four magnitudes; the other extracts four signs.
    const uint32_t magnitude = __byte_perm(0x3c383000u, 0x4c484440u, packed & 0x7777u);
    const uint32_t sign = __byte_perm(0, 0x80808080u, (packed >> 1) & 0x4444u);
    return magnitude | sign;
}

// One MMA operand register holds four consecutive E4M3 elements. Every E2M1
// value has an exact E4M3 encoding, so mixed and packed inputs share the MMA.
// Returns an MMA register holding four E4M3 values from logical column `k` of
// `row` in `data`. `pitch` is the byte stride between rows and `rows` is their
// count. Rows beyond the input contribute zero; FP4 values are decoded on load.
template <bool FP4>
__device__ uint32_t operand(const uint8_t* data, int64_t pitch, int row, int rows, int k) {
    if (row >= rows) return 0;
    const auto ptr = data + row * pitch + (FP4 ? k / 2 : k);
    if constexpr (FP4) return unpack_e2m1(uint16_t(ptr[0]) | (uint16_t(ptr[1]) << 8));
    return uint32_t(ptr[0]) | uint32_t(ptr[1]) << 8 | uint32_t(ptr[2]) << 16 | uint32_t(ptr[3]) << 24;
}

// Lane/register mapping follows ACTLIZE's PPU0015_16x16x32 MMA_Traits.
// A segmented tile never crosses a 256-element boundary because K advances by 32.
// Computes a scaled 16-row output tile from the operands and scales in `p`,
// adds its optional addend and writes the result. `row0` and `col_base`
// override the tile origin in elements; negative values use the launch grid.
template <bool Segmented, bool A4, bool B4, typename Out>
__device__ void block_gemm(BlockArgs p, int row0 = -1, int col_base = -1) {
    const int lane = threadIdx.x % 32;
    if (row0 < 0) row0 = blockIdx.y * 16;
    const int col0 = (col_base < 0 ? int(blockIdx.x) * 64 : col_base) + threadIdx.x / 32 * 16;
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
        cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
            a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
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
// Returns the four packed UE8M0 codes for `row` and K128 group `kb` from the
// per-row K32 scale descriptor `s`.
__device__ __forceinline__ uint32_t scale_word(Scales s, int row, int kb) {
    return static_cast<const uint32_t*>(s.data)[row * s.row_stride + kb * s.k_stride];
}

// Decodes byte `byte` (0 through 3, least significant first) of packed UE8M0
// `word` to its FP32 multiplier, including the NaN code.
__device__ __forceinline__ float exponent_scale(uint32_t word, int byte) {
    const uint32_t e = (word >> (byte * 8)) & 255;
    return __uint_as_float(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : e << 23);
}

// Adds a scaled K64 FP4 product to the eight FP32 values in `accum`.
// a0..a3 and b0..b3 hold the operand fragments. The scale words contain the
// UE8M0 codes for each K32 group in the order expected by the MMA instruction.
__device__ __forceinline__ void accumulate_fp4_fragment(
    float (&accum)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t a_scales, uint32_t b_scales) {
    float v[8];
    cute::PPU0015_16x16x64_F32F4F4F32_TN::fma(
        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
        a0, a1, a2, a3, b0, b1, b2, b3, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
        a_scales, b_scales, 0u, 0u);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        accum[i] += v[i];
}

// Loads four elements at logical column `k` from a row starting at `ptr`. The
// fragment address must be two-byte aligned for packed FP4 or four-byte aligned
// for FP8. Returns four E4M3 bytes in one MMA register.
template <bool FP4>
__device__ __forceinline__ uint32_t aligned_fragment(const uint8_t* ptr, int k) {
    if constexpr (FP4) return unpack_e2m1(*reinterpret_cast<const uint16_t*>(ptr + k / 2));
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

    // Computes the permitted UE8M0 code interval for a dot product of `k`
    // elements in this operand format.
    __device__ explicit SafeScaleRange(int k) {
        const int ceil_log2_k = 32 - __clz(static_cast<uint32_t>(k - 1));
        const int max_exponent = (127 - ceil_log2_k) / 2 - (FP4 ? 3 : 9);
        span = 127 + max_exponent - min_code;
    }
    // Returns whether UE8M0 exponent `code` falls within this operand's safe
    // preparation range.
    __device__ __forceinline__ bool contains(uint32_t code) const {
        return code - min_code <= span;
    }
};

// Decodes and scales a block of rows from `p.data` into BF16 `p.output` using
// `p.sf`. The operand-relative CTA index `block` selects the rows;
// `p.unsafe_rows` records which rows require recomputation.
template <bool FP4, bool Segmented, bool General>
__device__ void expand_scaled_operand(OperandArgs p, int block) {
    const SafeScaleRange<FP4> range(p.k);
    const int lane = threadIdx.x % 32;
    const int row = block * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= p.rows) return;
    using BVec = cutlass::AlignedArray<uint32_t, 4, 16>;
    auto dst = static_cast<BVec*>(p.output) + int64_t(row) * (p.k / 8);
    const auto src = p.data + row * p.pitch;
    bool unsafe = false;
    for (int k = lane * 8; k < p.k; k += 256) {
        const int64_t physical_k = Segmented ? int64_t(k / 256) * 384 + k % 256 : k;
        float factor;
        if constexpr (General) {
            factor = scale_at<true>(p.sf, row, k);
            const uint32_t bits = __float_as_uint(factor);
            // Positive powers of two in the proven interval preserve every input bit.
            unsafe |= (bits & 0x807fffffu) != 0 || !range.contains(bits >> 23);
        } else {
            const uint32_t word = scale_word(p.sf, row, k / 128);
            const uint32_t exponent = (word >> ((k / 32 % 4) * 8)) & 255u;
            unsafe |= !range.contains(exponent);
            factor = __uint_as_float(exponent << 23);
        }
        uint32_t words[2];
        if constexpr (FP4) {
            const auto x = *reinterpret_cast<const uint32_t*>(src + physical_k / 2);
            words[0] = unpack_e2m1(uint16_t(x));
            words[1] = unpack_e2m1(uint16_t(x >> 16));
        } else {
            const auto x = *reinterpret_cast<const uint2*>(src + physical_k);
            words[0] = x.x;
            words[1] = x.y;
        }
        BVec result;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto pair = uint16_t(words[i / 2] >> (16 * (i % 2)));
            const __half2 h = static_cast<__half2>(__hg_cvt_fp8x2_to_halfraw2(pair, __HG_E4M3));
            const float2 f = __half22float2(h);
            result[i] = uint32_t(BF16(f.x * factor).raw()) | (uint32_t(BF16(f.y * factor).raw()) << 16);
        }
        dst[k / 8] = result;
    }
    const bool any = __any_sync(0xffffffff, unsafe);
    if (!lane) p.unsafe_rows[row] = any;
}

// A CTA owns rows of exactly one operand. Both input conversions share one launch.
// Prepares the quantized inputs in `p.a` and `p.b` into their respective BF16
// outputs and per-row flags. The first `p.blocks_a` CTAs process A, and the
// remaining CTAs process B.
template <bool A4, bool B4, bool Segmented, bool General = false>
__device__ void prepare_operands(PrepareArgs p) {
    const int block = int(blockIdx.x);
    if (block < p.blocks_a) expand_scaled_operand<A4, Segmented, General>(p.a, block);
    else expand_scaled_operand<B4, false, General>(p.b, block - p.blocks_a);
}

// Writes this lane's eight FP32 accumulators per 16-row tile to the output in p.
// Row and col locate the first result. A row bias shares four column values
// across the rows and tiles. A full addend uses its row stride.
template <typename Out, bool RowBias, int Tiles = 1>
__device__ __forceinline__ void store_tiles(const BlockArgs& p, int row, int col, const float (*accum)[8]) {
    const auto* c = static_cast<const Out*>(p.addend);
    float bias[4];
    if constexpr (RowBias) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) bias[q] = float(c[col + (q / 2) * 8 + q % 2]);
    }
    #pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int m = row + t * 16 + (r / 2 % 2) * 8, q = (r / 4) * 2 + r % 2;
            const int n = col + (q / 2) * 8 + q % 2;
            if (m < p.m) {
                float sum = accum[t][r];
                if constexpr (RowBias) sum += bias[q];
                else if (c) sum += float(c[m * p.pitch_c + n]);
                static_cast<Out*>(p.out)[m * p.pitch_d + n] = Out(sum);
            }
        }
    }
}

// Writes a scaled output tile for the packed per-row K32 scales in `p.sa` and
// `p.sb`. The descriptor `p` supplies operand storage, strides, dimensions,
// output, and an optional addend. SplitK assigns the warps different portions
// of the same dot product.
template <bool Segmented, bool A4, bool B4, typename Out, bool SplitK = false, bool RowBias = false>
__device__ void packed_gemm(BlockArgs p) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tile_n = (SplitK ? blockIdx.x : blockIdx.x * 4 + warp) * 16;
    if (tile_n >= p.n) return;
    const int k_lane = (lane % 4) * 4;
    const int row = blockIdx.y * 16 + lane / 4;
    const int col = tile_n + (lane % 4) * 2;
    const int ar[] = {min(row, p.m - 1), min(row + 8, p.m - 1)};
    const auto a0 = p.a + p.pitch_a * ar[0], a1 = p.a + p.pitch_a * ar[1];
    const auto b0 = p.b + p.pitch_b * (tile_n + lane / 4), b1 = b0 + 8 * p.pitch_b;
    float accum[8] = {};
    for (int kb = SplitK ? warp : 0; kb < p.k / 128; kb += SplitK ? 4 : 1) {
        const uint32_t sa[] = {scale_word(p.sa, ar[0], kb), scale_word(p.sa, ar[1], kb)};
        const uint32_t sb[] = {scale_word(p.sb, col, kb), scale_word(p.sb, col + 1, kb),
                               scale_word(p.sb, col + 8, kb), scale_word(p.sb, col + 9, kb)};
        const int64_t ak = Segmented ? int64_t(kb / 2) * 384 + (kb % 2) * 128 : kb * 128;
        const auto ax = a0 + ak / (A4 ? 2 : 1), ay = a1 + ak / (A4 ? 2 : 1);
        const auto bx = b0 + kb * (B4 ? 64 : 128), by = b1 + kb * (B4 ? 64 : 128);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = j * 32 + k_lane;
            float frag[8];
            cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                frag[0], frag[1], frag[2], frag[3], frag[4], frag[5], frag[6], frag[7],
                aligned_fragment<A4>(ax, k), aligned_fragment<A4>(ay, k),
                aligned_fragment<A4>(ax, k + 16), aligned_fragment<A4>(ay, k + 16),
                aligned_fragment<B4>(bx, k), aligned_fragment<B4>(bx, k + 16),
                aligned_fragment<B4>(by, k), aligned_fragment<B4>(by, k + 16),
                0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                accum[r] += (frag[r] * exponent_scale(sa[(r / 2) % 2], j)) *
                            exponent_scale(sb[(r / 4) * 2 + r % 2], j);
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
    store_tiles<Out, RowBias>(p, row, col, &accum);
}

// Mirror the PPU0015 byte-copy atom's linear mode. Packed FP4 occupies
// half the byte width of FP8. Global pitch is expressed in bytes.
// Issues an asynchronous copy from `base` to shared-memory panel `dst`. The
// source has `rows` rows of `ld` bytes each. The tile starts at row `row` and
// byte column `col` and covers `Rows` rows of `Width` bytes each. The caller
// commits and waits before consuming the panel.
template <int Rows, int Width>
__device__ __forceinline__ void panel_to_tsm(uint8_t* dst, const uint8_t* base, int rows,
                                              int ld, int row, int col) {
    const uint32_t addr = deep_gemm::arch::smem_ptr_to_uint(dst);
    asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b8 "
                 "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;"
                 :: "r"(addr), "l"(base), "r"(ld), "r"(rows), "r"(1),
                    "r"(Width), "r"(Rows), "r"(1), "l"(uint64_t(ld)), "l"(uint64_t(ld) * rows),
                    "r"(col), "r"(row), "r"(0), "r"(Width == 128 ? 0 : 1) : "memory");
}

// Computes 64 output columns for up to `Reuse` consecutive 16-row tiles. Reads
// quantized A and B and packed K32 scales from `p`, adds its optional addend,
// and writes the output using its row stride.
template<bool Segmented, bool A4, bool B4, typename Out, int Reuse, bool PostMmaCopy, bool RowBias = false,
         bool PadTail = false>
__device__ void aiu_narrow_gemm(BlockArgs p) {
    static_assert(!PostMmaCopy || (Reuse == 1 && !(A4 && B4)));
    static_assert(!PadTail || (RowBias && !Segmented && !PostMmaCopy));
    constexpr int kPanel = 128, kScaleGroup = 32;
    const int panels = p.k / kPanel + int(PadTail && p.k % kPanel != 0);
    constexpr int ak = A4 ? 64 : 128, bk = B4 ? 64 : 128;
    __shared__ __align__(128) uint8_t a[2][16 * Reuse][ak], b[2][64][bk];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, m0 = blockIdx.y * 16 * Reuse, n0 = blockIdx.x * 64;
    const int i = lane / 4, j = warp * 16 + 2 * (lane % 4);
    // Issues the A and B panel copies for K group `g` into the corresponding
    // double-buffer slot.
    auto issue = [&](int g) {
        const int off = Segmented ? (g / 2) * 384 + (g % 2) * 128 : g * ak;
        if (warp == 0) panel_to_tsm<16 * Reuse, ak>(&a[g % 2][0][0], p.a, p.m, p.pitch_a, m0, off);
        if (warp == 1) panel_to_tsm<64, bk>(&b[g % 2][0][0], p.b, p.n, p.pitch_b, n0, g * bk);
        asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    };
    const SafeScaleRange<true> safe_range(p.k);
    float acc[Reuse][8] = {};
    issue(0);
    for (int g = 0; g < panels; ++g) {
        asm volatile("ppu.cp.async.wait_all;" ::: "memory");
        __syncthreads();
        // One FP8 output-row tile starts its first MMA before the next
        // panel copy, leaving three K32 groups to overlap that transfer.
        if constexpr (!PostMmaCopy) {
            if (g + 1 < panels) issue(g + 1);
        }
        // N is a multiple of the MMA width. Inactive warps still issue
        // their copies and reach every CTA barrier before skipping math.
        if constexpr (PadTail) {
            if (n0 + warp * 16 >= p.n) continue;
        }
        // The AIU pads the last panel with zeroes. The unused exponent
        // bytes can contain any bit pattern. Pair zeroes with unit scales
        // so no padded product observes a NaN or infinity.
        const auto panel_scales = [&](const Scales& scales, int row, int group) {
            const uint32_t word = scale_word(scales, row, group);
            if constexpr (PadTail) {
                constexpr uint32_t kUnitExponents = 0x7f7f7f7fu;
                constexpr int kBitsPerScale = 8;
                const int tail = (p.k % kPanel) / kScaleGroup;
                if (tail && group == panels - 1) {
                    const uint32_t valid = (1u << (tail * kBitsPerScale)) - 1;
                    return (word & valid) | (kUnitExponents & ~valid);
                }
            }
            return word;
        };
        const auto& ar = a[g % 2]; const auto& br = b[g % 2];
        if constexpr (A4 && B4) {
            const int rB = warp * 16 + i;
            const uint32_t sb0 = panel_scales(p.sb, n0 + rB, g), sb1 = panel_scales(p.sb, n0 + rB + 8, g);
            // Match the established FP4 safe range. Outside it, compute the
            // K32 fragments with FP8 decode so overflow, underflow and UE8M0
            // exceptional codes have the same behavior as the original kernel.
            uint32_t a_scales0[Reuse], a_scales1[Reuse];
            #pragma unroll
            for (int t = 0; t < Reuse; ++t) {
                a_scales0[t] = panel_scales(p.sa, min(m0 + 16 * t + i, p.m - 1), g);
                a_scales1[t] = panel_scales(p.sa, min(m0 + 16 * t + i + 8, p.m - 1), g);
            }
            bool unsafe = false;
            #pragma unroll
            for (int code = 0; code < 4; ++code) {
                unsafe |= !safe_range.contains((sb0 >> (8 * code)) & 255u) ||
                          !safe_range.contains((sb1 >> (8 * code)) & 255u);
            }
            #pragma unroll
            for (int t = 0; t < Reuse; ++t) {
                const uint32_t sa0 = a_scales0[t];
                const uint32_t sa1 = a_scales1[t];
                #pragma unroll
                for (int code = 0; code < 4; ++code) {
                    unsafe |= !safe_range.contains((sa0 >> (8 * code)) & 255u) ||
                              !safe_range.contains((sa1 >> (8 * code)) & 255u);
                }
            }
            if (__any_sync(0xffffffffu, unsafe)) {
                const uint32_t bs[4] = {panel_scales(p.sb, n0 + j, g), panel_scales(p.sb, n0 + j + 1, g),
                                      panel_scales(p.sb, n0 + j + 8, g), panel_scales(p.sb, n0 + j + 9, g)};
                #pragma unroll
                for (int part = 0; part < 4; ++part) {
                    const int k = part * 32 + 4 * (lane % 4);
                    #pragma unroll
                    for (int t = 0; t < Reuse; ++t) {
                        const uint32_t as0 = a_scales0[t];
                        const uint32_t as1 = a_scales1[t];
                        float v[8];
                        cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                            aligned_fragment<true>(ar[16 * t + i], k), aligned_fragment<true>(ar[16 * t + i + 8], k),
                            aligned_fragment<true>(ar[16 * t + i], k + 16), aligned_fragment<true>(ar[16 * t + i + 8], k + 16),
                            aligned_fragment<true>(br[rB], k), aligned_fragment<true>(br[rB], k + 16),
                            aligned_fragment<true>(br[rB + 8], k), aligned_fragment<true>(br[rB + 8], k + 16),
                            0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
                        #pragma unroll
                        for (int r = 0; r < 8; ++r)
                            acc[t][r] += (v[r] * exponent_scale((r / 2 % 2) ? as1 : as0, part)) *
                                       exponent_scale(bs[(r / 4) * 2 + r % 2], part);
                    }
                }
                continue;
            }
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int byte = half * 32 + 4 * (lane % 4);
                const uint32_t bs = ((sb0 >> (16 * half)) & 0xffffu) | ((sb1 >> (16 * half)) << 16);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(br[rB] + byte);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(br[rB] + byte + 16);
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(br[rB + 8] + byte);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(br[rB + 8] + byte + 16);
                #pragma unroll
                for (int t = 0; t < Reuse; ++t) {
                    const uint32_t sa0 = a_scales0[t];
                    const uint32_t sa1 = a_scales1[t];
                    const uint32_t as = ((sa0 >> (16 * half)) & 0xffffu) | ((sa1 >> (16 * half)) << 16);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(ar[16 * t + i] + byte);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(ar[16 * t + i + 8] + byte);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(ar[16 * t + i] + byte + 16);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(ar[16 * t + i + 8] + byte + 16);
                    accumulate_fp4_fragment(acc[t], a0, a1, a2, a3, b0, b1, b2, b3, as, bs);
                }
            }
            continue;
        }
        const uint32_t bs[4] = {panel_scales(p.sb, n0 + j, g), panel_scales(p.sb, n0 + j + 1, g),
                              panel_scales(p.sb, n0 + j + 8, g), panel_scales(p.sb, n0 + j + 9, g)};
        #pragma unroll
        for(int part = 0;part < 4;++part) {
            const int k = part * 32 + 4 * (lane % 4), rB = 16 * warp + i;
            #pragma unroll
            for(int t = 0;t < Reuse;++t) {
                const uint32_t as0 = panel_scales(p.sa, min(m0 + 16 * t + i, p.m - 1), g);
                const uint32_t as1 = panel_scales(p.sa, min(m0 + 16 * t + i + 8, p.m - 1), g);
                float v[8];
                cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                    v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                    aligned_fragment<A4>(ar[16 * t + i], k), aligned_fragment<A4>(ar[16 * t + i + 8], k),
                    aligned_fragment<A4>(ar[16 * t + i], k + 16), aligned_fragment<A4>(ar[16 * t + i + 8], k + 16),
                    aligned_fragment<B4>(br[rB], k), aligned_fragment<B4>(br[rB], k + 16),
                    aligned_fragment<B4>(br[rB + 8], k), aligned_fragment<B4>(br[rB + 8], k + 16),
                    0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
                #pragma unroll
                for(int r = 0;r < 8;++r)
                    acc[t][r] += (v[r] * exponent_scale((r / 2) % 2 ? as1 : as0, part)) * exponent_scale(bs[(r / 4) * 2 + r % 2], part);
            }
            if constexpr (PostMmaCopy) {
                if (part == 0 && g + 1 < panels) issue(g + 1);
            }
        }
    }
    if constexpr (PadTail) {
        if (n0 + warp * 16 >= p.n) return;
    }
    store_tiles<Out, RowBias, Reuse>(p, m0 + i, n0 + j, acc);
}

// The mixed Split-K epilogue writes adjacent BF16 columns together.
template <int Tiles>
__device__ __forceinline__ void store_mixed_split_k_bias(const BlockArgs& p, int row, int col, const float (*accum)[8]) {
    using Out = BF16;
    const auto* c = static_cast<const Out*>(p.addend);
    using Traits = epilogue::EpilogueElementTraits<Out>;
    constexpr unsigned kPairAlignment = sizeof(uint32_t);
    const auto addresses = reinterpret_cast<uintptr_t>(p.out) | reinterpret_cast<uintptr_t>(c);
    if (addresses % kPairAlignment == 0 && p.pitch_d % 2 == 0) {
        #pragma unroll
        for (int col_pair = 0; col_pair < 2; ++col_pair) {
            const int n = col + col_pair * 8;
            const uint32_t pair = *reinterpret_cast<const uint32_t*>(c + n);
            const float bias_low = __uint_as_float(pair << 16);
            const float bias_high = __uint_as_float(pair & 0xffff0000u);
            #pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                #pragma unroll
                for (int row_half = 0; row_half < 2; ++row_half) {
                    const int m = row + t * 16 + row_half * 8;
                    const int i = col_pair * 4 + row_half * 2;
                    if (m < p.m) {
                        auto* dst = static_cast<Out*>(p.out) + int64_t(m) * p.pitch_d + n;
                        *reinterpret_cast<uint32_t*>(dst) =
                            Traits::cvt_pack(accum[t][i + 1] + bias_high, accum[t][i] + bias_low);
                    }
                }
            }
        }
        return;
    }
    store_tiles<BF16, true, Tiles>(p, row, col, accum);
}

// The K partitions share no data before this reduction. Reuse each warp's
// retired input panel for its partial sums, then apply the row bias only once.
template <int Parts, int Reuse, class Panels>
__device__ __forceinline__ void finish_w4_bias(const W4A8TileArgs& p, int row, int col,
                                               Panels& a, float (&acc)[Reuse][8]) {
    const int part = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int i = lane / 4, j = lane % 4;
    using Partial = float[Reuse][8][32];
    if constexpr (Parts > 1) {
        // Each warp owns its own shared A panel. It can release this
        // storage for partials as soon as that warp completes the loop.
        static_assert(sizeof(Partial) <= sizeof(a[0]));
        if (part) {
            auto& own = *reinterpret_cast<Partial*>(a[part]);
            #pragma unroll
            for (int t = 0; t < Reuse; ++t)
                #pragma unroll
                for (int r = 0; r < 8; ++r) own[t][r][lane] = acc[t][r];
        }
        __syncthreads();
        if (part) return;
        #pragma unroll
        for (int warp = 1; warp < Parts; ++warp) {
            const auto& other = *reinterpret_cast<Partial*>(a[warp]);
            #pragma unroll
            for (int t = 0; t < Reuse; ++t)
                #pragma unroll
                for (int r = 0; r < 8; ++r) acc[t][r] += other[t][r][lane];
        }
    }
    #pragma unroll
    for (int t = 0; t < Reuse; ++t) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int m = row + t * 16 + i + (r / 2 % 2) * 8;
            if (m < p.m)
                acc[t][r] *= static_cast<const float*>(p.sa.data)[m] * p.inv_scale;
        }
    }
    store_mixed_split_k_bias<Reuse>(p, row + i, col + 2 * j, acc);
}

// A warp streams a 16-column stripe. K partitions are independent until
// the final FP32 reduction. Read each weight panel once for the row tiles.
template <int Parts, int Reuse>
__device__ void w4a8_bias_stripe(const W4A8TileArgs& p) {
    constexpr int Stages = 2;
    constexpr int Rows = Reuse * 16, BytesA = 128;
    __shared__ __align__(128) uint8_t a[Parts][Stages][Rows][BytesA];
    __shared__ __align__(128) uint8_t b[Parts][Stages][16][64];
    const int part = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int i = lane / 4, j = lane % 4;
    const int row = blockIdx.y * Rows, col = blockIdx.x * 16;
    const int groups = p.k / 128;
    const int first = groups * part / Parts, last = groups * (part + 1) / Parts;
    const auto issue = [&](int g) {
        const int stage = g % Stages;
        panel_to_tsm<Rows, 128>(&a[part][stage][0][0], p.a, p.m, p.k, row, g * 128);
        deep_gemm::arch::aiu_bulk_tensor_load_bf16<16, 32>(
            reinterpret_cast<BF16*>(b[part][stage]), reinterpret_cast<const BF16*>(p.b),
            p.n, p.k / 4, col, 32 * g);
        asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    };
    float acc[Reuse][8] = {};
    issue(first);
    for (int g = first; g < last; ++g) {
        const auto& ar = a[part][g % Stages];
        const auto& br = b[part][g % Stages];
        uint32_t sb[2];
        const auto* s = static_cast<const uint8_t*>(p.sb.data) + int64_t(col / 64) * p.k * 2 +
                        (col % 64) / 4 + i * 16 + 256 * g;
        sb[0] = *reinterpret_cast<const uint32_t*>(s);
        sb[1] = *reinterpret_cast<const uint32_t*>(s + 128);
        asm volatile("ppu.cp.async.wait_all;" ::: "memory");
        if (g + 1 < last) issue(g + 1);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t bf[4];
            const int base = deep_gemm::arch::smem_ptr_to_tsm_base(&br[0][0], 0);
            deep_gemm::arch::tsm_ldmatrix_swzl_bf16<32, true>(base + 2 * half, bf);
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint32_t w[4];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint32_t e = (sb[half] >> (16 * r + 8 * q)) & 255u;
                    const uint32_t delta = (e - 114u) * 0x04040404u;
                    const uint32_t lo = (0x0a080400u + delta) & 0xffffff00u, hi = 0x12100e0cu + delta;
                    const uint32_t codes = bf[r * 2 + q];
                    w[2 * r] = w4a8_e5m2(codes, lo, hi);
                    w[2 * r + 1] = w4a8_e5m2(codes >> 16, lo, hi);
                }
                // The packed B fragment owns eight adjacent K positions per
                // lane. Read the matching pair of FP8 registers from A.
                const int kk = 64 * half + 32 * q + 8 * j;
                #pragma unroll
                for (int t = 0; t < Reuse; ++t) {
                    const auto x = *reinterpret_cast<const uint2*>(ar[16 * t + i] + kk);
                    const auto y = *reinterpret_cast<const uint2*>(ar[16 * t + i + 8] + kk);
                    auto& d = acc[t];
                    cute::PPU0015_16x16x32_F32E4M3E5M2F32_TN::fma(
                        d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], x.x, y.x, x.y, y.y,
                        w[0], w[1], w[2], w[3], d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]);
                }
            }
        }
    }
    finish_w4_bias<Parts, Reuse>(p, row, col, a, acc);
}

// A K256 panel covers two K128 halves with one AIU request per operand.
// Segmented A advances 384 physical bytes and skips its 128-byte hole;
// contiguous A advances 256 bytes. Both halve mainloop commits and waits.
// Computes scaled FP8 output tiles using K256 panels. The descriptor `p`
// supplies the A and B buffers, scale words, byte pitches, optional addend and
// output. Segmented A advances by 384 bytes per panel.
template<typename Out, int Reuse, bool Segmented>
__device__ void aiu_k256_segmented_gemm(BlockArgs p) {
    __shared__ __align__(128) uint8_t a[2][16 * Reuse][256], b[2][64][256];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int m0 = blockIdx.y * 16 * Reuse, n0 = blockIdx.x * 64;
    const int i = lane / 4, j = warp * 16 + 2 * (lane % 4);
    // Issues the A and B panel copies for K group `g` into the corresponding
    // double-buffer slot.
    auto issue = [&](int g) {
        if(warp == 0) panel_to_tsm<16 * Reuse, 256>(&a[g % 2][0][0], p.a, p.m, p.pitch_a, m0,
                                                 Segmented ? g * 384 : g * 256);
        if(warp == 1) panel_to_tsm<64, 256>(&b[g % 2][0][0], p.b, p.n, p.pitch_b, n0, g * 256);
        asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    };
    float acc[Reuse][8] = {};
    issue(0);
    for(int g = 0;g < p.k / 256;++g) {
        asm volatile("ppu.cp.async.wait_all;" ::: "memory");
        __syncthreads();
        if constexpr (Reuse != 1) {
            if(g + 1 < p.k / 256) issue(g + 1);
        }
        const auto& ar = a[g % 2];const auto& br = b[g % 2];
        #pragma unroll
        for(int half = 0;half < 2;++half) {
            const int group = 2 * g + half;
            const uint32_t bs[4] = {scale_word(p.sb, n0 + j, group), scale_word(p.sb, n0 + j + 1, group),
                                  scale_word(p.sb, n0 + j + 8, group), scale_word(p.sb, n0 + j + 9, group)};
            #pragma unroll
            for(int part = 0;part < 4;++part) {
                const int k = half * 128 + part * 32 + 4 * (lane % 4), rB = 16 * warp + i;
                #pragma unroll
                for(int t = 0;t < Reuse;++t) {
                    const uint32_t as0 = scale_word(p.sa, min(m0 + 16 * t + i, p.m - 1), group);
                    const uint32_t as1 = scale_word(p.sa, min(m0 + 16 * t + i + 8, p.m - 1), group);
                    float v[8];
                    cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                        aligned_fragment<false>(ar[16 * t + i], k), aligned_fragment<false>(ar[16 * t + i + 8], k),
                        aligned_fragment<false>(ar[16 * t + i], k + 16), aligned_fragment<false>(ar[16 * t + i + 8], k + 16),
                        aligned_fragment<false>(br[rB], k), aligned_fragment<false>(br[rB], k + 16),
                        aligned_fragment<false>(br[rB + 8], k), aligned_fragment<false>(br[rB + 8], k + 16),
                        0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
                    #pragma unroll
                    for(int r = 0;r < 8;++r)
                        acc[t][r] += (v[r] * exponent_scale((r / 2) % 2 ? as1 : as0, part)) *
                                   exponent_scale(bs[(r / 4) * 2 + r % 2], part);
                }
                // The seven remaining K32 groups hide the next 2D copy while
                // the first group reaches the tensor pipe without copy issue.
                if constexpr (Reuse == 1) {
                    if (half == 0 && part == 0 && g + 1 < p.k / 256) issue(g + 1);
                }
            }
        }
    }
    #pragma unroll
    for(int t = 0;t < Reuse;++t) {
        #pragma unroll
        for(int r = 0;r < 8;++r) {
            const int m = m0 + 16 * t + i + (r / 2 % 2) * 8, n = n0 + j + (r / 4) * 8 + r % 2;
            if(m < p.m) {
                float sum = acc[t][r];
                if(p.addend) sum += float(static_cast<const Out*>(p.addend)[m * p.pitch_c + n]);
                static_cast<Out*>(p.out)[m * p.pitch_d + n] = Out(sum);
            }
        }
    }
}

// One warp computes four output columns. Each logical column occupies four
// consecutive MMA columns, one per K32 slice of the same K128 group.
// Four adjacent groups of four lanes therefore fetch a complete 128-byte
// weight row. The diagonal dot products use matching activation slices.
// Writes 16 columns of the single-row FP8 product described by `p`, applying
// its packed K32 scales and optional addend.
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
            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
            a.x, a.x, a.y, a.y, x.x, x.y, y.x, y.y, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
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
// Reduces the K dimension across warps for 16 columns of a single output row.
// The descriptor `p` supplies the quantized operands, scales, optional addend
// and destination.
template <bool Segmented, bool A4, bool B4, typename Out, bool General = false>
__device__ void single_row_gemm(BlockArgs p) {
    if constexpr (!A4 && !B4 && !General) {
        if (((reinterpret_cast<uintptr_t>(p.a) | reinterpret_cast<uintptr_t>(p.b) | p.pitch_b) & 7) == 0) {
            striped_gemv<Segmented, Out>(p);
            return;
        }
    }
    constexpr int warps = 4;
    const SafeScaleRange<true> fp4_range(p.k);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n0 = blockIdx.x * 16, row_b = n0 + lane / 4;
    const auto b0 = p.b + row_b * p.pitch_b;
    const auto b1 = b0 + 8 * p.pitch_b;
    const int col = n0 + (lane % 4) * 2;
    float accum[8] = {};
    for (int kb = warp; kb < p.k / 128; kb += warps) {
        const int64_t ka = Segmented ? int64_t(kb / 2) * 384 + kb % 2 * 128 : kb * 128;
        const auto a = p.a + ka / (A4 ? 2 : 1);
        const auto x = b0 + kb * (B4 ? 64 : 128), y = b1 + kb * (B4 ? 64 : 128);
        const uint32_t sa = General ? 0 : scale_word(p.sa, 0, kb);
        if constexpr (A4 && B4 && !General) {
            const uint32_t sb0 = scale_word(p.sb, row_b, kb), sb1 = scale_word(p.sb, row_b + 8, kb);
            bool unsafe = false;
            #pragma unroll
            for (int j = 0;j < 4;++j)
                unsafe |= !fp4_range.contains((sa >> (8 * j)) & 255) || !fp4_range.contains((sb0 >> (8 * j)) & 255) ||
                          !fp4_range.contains((sb1 >> (8 * j)) & 255);
            if (!__any_sync(0xffffffff, unsafe)) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k = h * 32 + (lane % 4) * 4;
                    const uint32_t aa = *reinterpret_cast<const uint32_t*>(a + k);
                    const uint32_t ab = *reinterpret_cast<const uint32_t*>(a + k + 16);
                    const uint32_t ae = (sa >> (16 * h)) & 0xffff;
                    const uint32_t be = ((sb0 >> (16 * h)) & 0xffff) | ((sb1 >> (16 * h)) << 16);
                    accumulate_fp4_fragment(accum, aa, aa, ab, ab,
                        *reinterpret_cast<const uint32_t*>(x + k), *reinterpret_cast<const uint32_t*>(x + k + 16),
                        *reinterpret_cast<const uint32_t*>(y + k), *reinterpret_cast<const uint32_t*>(y + k + 16),
                        ae | (ae << 16), be);
                }
                continue;
            }
        }
        uint32_t sb[4];
        if constexpr (!General) {
            #pragma unroll
            for (int i = 0;i < 4;++i) sb[i] = scale_word(p.sb, col + i / 2 * 8 + i % 2, kb);
        }
        #pragma unroll
        for (int j = 0;j < 4;++j) {
            const int k = j * 32 + (lane % 4) * 4;
            const auto aa = aligned_fragment<A4>(a, k), ab = aligned_fragment<A4>(a, k + 16);
            float v[8];
            cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], aa, aa, ab, ab,
                aligned_fragment<B4>(x, k), aligned_fragment<B4>(x, k + 16),
                aligned_fragment<B4>(y, k), aligned_fragment<B4>(y, k + 16), 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int i = 0;i < 4;++i) {
                const int index = (i / 2) * 4 + i % 2;
                const float fa = General ? scale_at(p.sa, 0, kb * 128 + j * 32) : exponent_scale(sa, j);
                const float fb = General ? scale_at(p.sb, col + i / 2 * 8 + i % 2, kb * 128 + j * 32) : exponent_scale(sb[i], j);
                accum[index] += (v[index] * fa) * fb;
            }
        }
    }
    __shared__ float partial[warps][16];
    if (lane < 4) {
        #pragma unroll
        for (int i = 0;i < 4;++i) partial[warp][lane * 2 + i / 2 * 8 + i % 2] = accum[i / 2 * 4 + i % 2];
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const int i = threadIdx.x;
        float sum = (partial[0][i] + partial[1][i]) + (partial[2][i] + partial[3][i]);
        if (p.addend) sum += float(static_cast<const Out*>(p.addend)[n0 + i]);
        static_cast<Out*>(p.out)[n0 + i] = Out(sum);
    }
}
// Stage a 64x128 logical tile using 16 E4M3 or 8 E2M1 bytes per load.
// Four padding words disperse the row accesses of an MMA over shared banks.
using Words4 = cutlass::AlignedArray<uint32_t, 4, 16>;
using Words2 = cutlass::AlignedArray<uint32_t, 2, 8>;
// Loads a 64-row K128 panel from `data` into shared buffer `tile`, zero-filling
// past `rows`. `pitch` is the source byte stride, `first` is the starting row,
// and `k0` is the starting offset in logical elements.
template <bool FP4>
__device__ void stage_tile(const uint8_t* data, int64_t pitch, int first, int rows,
                           int64_t k0, uint32_t (&tile)[64][36]) {
    #pragma unroll
    for (int s = threadIdx.x; s < 64 * 8; s += 128) {
        const int r = s / 8, chunk = s % 8;
        Words4 expanded{};
        if (first + r < rows) {
            const auto ptr = data + (first + r) * pitch + (k0 + chunk * 16) / (FP4 ? 2 : 1);
            if constexpr (FP4) {
                const auto raw = *reinterpret_cast<const Words2*>(ptr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) expanded[i] = unpack_e2m1(raw[i / 2] >> (16 * (i % 2)));
            } else {
                expanded = *reinterpret_cast<const Words4*>(ptr);
            }
        }
        *reinterpret_cast<Words4*>(&tile[r][chunk * 4]) = expanded;
    }
}

// Writes the scaled 64-by-64 tile at output row `m0` and column `n0`. The
// descriptor `p` supplies quantized operands, packed scales, strides and an
// optional addend.
template <bool Segmented, bool A4, bool B4, typename Out, bool ColumnTail = false>
__device__ void compute_tile(BlockArgs p, int m0, int n0) {
    __shared__ __align__(16) uint32_t atile[64][36], btile[64][36];
    __shared__ uint32_t ascale[64], bscale[64];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wm = warp / 2 * 32, wn = warp % 2 * 32;
    const int rm = wm + lane / 4, cn = wn + (lane % 4) * 2;
    float acc[2][2][8] = {};
    for (int kb = 0; kb < p.k / 128; ++kb) {
        const int64_t ak = Segmented ? int64_t(kb / 2) * 384 + kb % 2 * 128 : kb * 128;
        stage_tile<A4>(p.a, p.pitch_a, m0, p.m, ak, atile);
        stage_tile<B4>(p.b, p.pitch_b, n0, p.n, kb * 128, btile);
        if (tid < 64) ascale[tid] = m0 + tid < p.m ? scale_word(p.sa, m0 + tid, kb) : 0x7f7f7f7fu;
        else {
            const int column = n0 + tid - 64;
            bscale[tid - 64] = !ColumnTail || column < p.n ? scale_word(p.sb, column, kb) : 0x7f7f7f7fu;
        }
        __syncthreads();
        uint32_t aw[2][2], bw[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) aw[i][j] = ascale[rm + i * 16 + j * 8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) bw[i][j] = bscale[cn + i * 16 + (j / 2) * 8 + j % 2];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kk = j * 8 + lane % 4;
            uint32_t a[2][4], b[2][4];
            #pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    a[tile][r] = atile[rm + tile * 16 + (r % 2) * 8][kk + (r / 2) * 4];
                    b[tile][r] = btile[wn + lane / 4 + tile * 16 + (r / 2) * 8][kk + (r % 2) * 4];
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    float v[8];
                    cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                        a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1], b[ni][2], b[ni][3],
                        0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        acc[mi][ni][r] += (v[r] * exponent_scale(aw[mi][r / 2 % 2], j)) *
                                         exponent_scale(bw[ni][r / 4 * 2 + r % 2], j);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = m0 + rm + mi * 16 + r / 2 % 2 * 8, n = n0 + cn + ni * 16 + r / 4 * 8 + r % 2;
                if (m < p.m && (!ColumnTail || n < p.n)) {
                    float value = acc[mi][ni][r];
                    if (p.addend) value += float(static_cast<const Out*>(p.addend)[m * p.pitch_c + n]);
                    static_cast<Out*>(p.out)[m * p.pitch_d + n] = Out(value);
                }
            }
        }
    }
}

// Writes the grid-selected 64-by-64 output tile from the operands, packed
// scales and optional addend in `p`.
template <bool Segmented, bool A4, bool B4, typename Out>
__device__ void tiled_gemm(BlockArgs p) {
    compute_tile<Segmented, A4, B4, Out>(p, blockIdx.y * 64, blockIdx.x * 64);
}

// Balance whole 64-row tiles across CTA rows. Ordinary strips exit after
// one vote. Each exceptional tile has one writer, including the tail.
// Use one CTA to rule out an entire rectangle when every exponent
// is representable. The fallback still tests individual 64 by 64 tiles.
template <bool A4, bool B4, typename Out, bool ColumnTail>
__device__ void repair_bias_rect(BlockArgs p) {
    constexpr int kTile = 64, kFlagBytes = sizeof(uint64_t), kStrip = 128 * kFlagBytes;
    const int row = blockIdx.y * kStrip, col = blockIdx.x * kStrip;
    const int tid = threadIdx.x;
    const int rows = min(kStrip, p.m - row), cols = min(kStrip, p.n - col);
    const auto any_flag = [&](const uint8_t* base, int count) {
        const int first = tid * kFlagBytes;
        if (first + kFlagBytes <= count && reinterpret_cast<uintptr_t>(base) % kFlagBytes == 0)
            return *reinterpret_cast<const uint64_t*>(base + first) != 0;
        unsigned mask = 0;
        #pragma unroll
        for (int i = 0; i < kFlagBytes; ++i)
            if (first + i < count) mask |= base[first + i];
        return mask != 0;
    };
    const bool unsafe = any_flag(p.unsafe_a + row, rows) | any_flag(p.unsafe_b + col, cols);
    if (!__syncthreads_or(unsafe)) return;
    #pragma unroll 1
    for (int m = 0; m < rows; m += kTile) {
        const bool bad_row = tid < kTile && m + tid < rows && p.unsafe_a[row + m + tid];
        #pragma unroll 1
        for (int n = 0; n < cols; n += kTile) {
            const bool bad_col = tid < kTile && n + tid < cols && p.unsafe_b[col + n + tid];
            if (__syncthreads_or(bad_row || bad_col))
                compute_tile<false, A4, B4, Out, ColumnTail>(p, row + m, col + n);
        }
    }
}

// Recomputes output tiles intersecting rows flagged by `p.unsafe_a` or
// `p.unsafe_b`. Reads the original quantized operands, scales and optional
// addend in `p`; overwrites only the affected tiles of `p.out`.
template <bool Segmented, bool A4, bool B4, typename Out, bool General = false, bool ColumnTail = false>
__device__ void repair_scaled_tiles(BlockArgs p) {
    const int m_tiles = (p.m + 63) / 64;
    const int strips = int(gridDim.y);
    const int rows_per_strip = ((m_tiles + strips - 1) / strips) * 64;
    const int first = blockIdx.y * rows_per_strip, n0 = blockIdx.x * 64;
    const int end = min(first + rows_per_strip, p.m), tid = threadIdx.x;
    const bool unsafe_b = tid < 64 && (!ColumnTail || n0 + tid < p.n) && p.unsafe_b[n0 + tid];
    bool unsafe = unsafe_b;
    for (int m = first + tid; m < end; m += 128) unsafe |= p.unsafe_a[m] != 0;
    if (!__syncthreads_or(unsafe)) return;
    for (int m0 = first; m0 < end; m0 += 64) {
        if (__syncthreads_or(unsafe_b || (tid < 64 && m0 + tid < end && p.unsafe_a[m0 + tid]))) {
            if constexpr (General) {
                for (int row = m0;row < min(m0 + 64, end);row += 16)
                    block_gemm<Segmented, A4, B4, Out>(p, row, n0);
            } else {
                compute_tile<Segmented, A4, B4, Out, ColumnTail>(p, m0, n0);
            }
        }
    }
}
}  // namespace deep_gemm::dense_fused
