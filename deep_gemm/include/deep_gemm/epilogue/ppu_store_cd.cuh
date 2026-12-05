#pragma once

#include <cooperative_groups.h>
#include <deep_gemm/common/epilogue_args.cuh>
#include <deep_gemm/epilogue/activation_quant_ops.cuh>
#include <cute/tensor.hpp>
#include <deep_gemm/epilogue/operators.cuh>

namespace deep_gemm {

// Blockwise BMM quantizes independent 32-column groups with packed UE8M0 scales.
template <class BaseEpilogue, int BlockM, int BlockN,
          class EpilogueOperator = epilogue::operators::CastToFP8WithClamp<>,
          class Output = cutlass::float_e4m3_t>
class PPUStoreCD : public BaseEpilogue {
public:
    static_assert(BlockN % 32 == 0);
    using ElementD = Output;
    using Arguments = PPUStoreCDArguments<typename BaseEpilogue::ThreadEpilogueOp::Params, ElementD>;
    using Params = Arguments;
    struct SharedStorage { cutlass::bfloat16_t values[BlockM * BlockN]; };
    using TensorStorage = SharedStorage;

    template <class ProblemShape>
    static constexpr Params to_underlying_arguments(const ProblemShape&, const Arguments& args, void*) {
        return args;
    }
    template <class ProblemShape>
    static size_t get_workspace_size(const ProblemShape&, const Arguments&) { return 0; }

    CUTLASS_DEVICE PPUStoreCD(const Params& args, SharedStorage& storage)
        : BaseEpilogue(typename BaseEpilogue::Params{}), args(args), storage(storage) {}

    template <class ProblemShape, class BlockShape, class BlockCoord,
              class Engine, class Layout, class TiledMma, class Residue>
    CUTLASS_DEVICE void operator()(const ProblemShape& problem, const BlockShape& shape,
                                  const BlockCoord& block, const cute::Tensor<Engine, Layout>& acc,
                                  TiledMma mma, const Residue& residue, int tid, char* smem) {
        using namespace cute;
        const auto coords = mma.get_thread_slice(tid).partition_C(
            make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{})));
        // The mainloop and epilogue share storage. Every warp must finish its
        // operand reads before this tile is overwritten, and its stores before reuse.
        cute::cp_async_wait<0>();
        __syncthreads();
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(acc); ++i) {
            storage.values[get<0>(coords(i)) * BlockN + get<1>(coords(i))] = cutlass::bfloat16_t(acc(i));
        }
        __syncthreads();
        EpilogueOperator epilogue_operator(args.epilogue_args);
        constexpr int Groups = BlockM * (BlockN / 32);
        const int lane = tid % 8;
        for (int group = tid / 8; group < Groups; group += blockDim.x / 8) {
            const int row = group / (BlockN / 32);
            const int col = group % (BlockN / 32) * 32;
            const int global_row = get<0>(block) * BlockM + row;
            const int global_col = get<1>(block) * BlockN + col;
            const auto* values = reinterpret_cast<const __ppu_bfloat162*>(
                storage.values + row * BlockN + col + lane * 4);
            const auto lo = values[0], hi = values[1];
            const auto exponent = epilogue_operator.prepare_fp8(lo, hi,
                global_row < get<0>(problem) && global_col < get<1>(problem));
            const uint32_t packed = epilogue_operator.cast_fp8(lo, hi, exponent);
            if (global_row < get<0>(problem) && global_col < get<1>(problem)) {
                *reinterpret_cast<uint32_t*>(args.ptr_D + int64_t(global_row) * get<0>(args.dD)
                                              + global_col + lane * 4) = packed;
                if (lane == 0)
                    epilogue_operator.store_sf(global_row, global_col, args.batch_idx, exponent);
            }
        }
        epilogue_operator.finalize();
        __syncthreads();
    }
protected:
    const Params& args;
    SharedStorage& storage;
};

CUTLASS_DEVICE float einsum_warp_amax(float maximum) {
    // For a nonnegative float, its unsigned bits preserve the ordering.
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fmaxf(0.f, maximum))));
}

template <class Base, int BM, int BN, int RowTiles, class Quantize, bool SmallRowWithSubgroups = false>
struct EinsumRegisterRow : PPUStoreCD<Base, BM, BN, epilogue::operators::CastToFP8WithClamp<>,
                                        typename Quantize::ElementD> {
    using Parent = PPUStoreCD<Base, BM, BN, epilogue::operators::CastToFP8WithClamp<>, typename Quantize::ElementD>;
    struct Params : Parent::Params { uint16_t* maxima; };
    using Arguments = Params;
    using SharedStorage = typename Parent::SharedStorage;

    CUTLASS_DEVICE EinsumRegisterRow(const Params& args, SharedStorage& storage)
        : Parent(args, storage), maxima_(args.maxima) {}

    template <class Problem, class Shape, class Block, class E, class L, class MMA, class Residue>
    CUTLASS_DEVICE void operator()(const Problem& problem, const Shape&, const Block& block,
                                  const cute::Tensor<E,L>& acc, MMA mma, const Residue&, int tid, char*) {
        using namespace cute;
        static_assert(cute::is_same_v<typename MMA::LayoutC_TV, cute::PPU0015_16x16_Row>);
        using WarpLayout = typename MMA::ThrLayoutVMNK;
        constexpr int warps_m = size<1>(WarpLayout{});
        constexpr int warps_n = size<2>(WarpLayout{});
        const int warp_n = tid / 32 / warps_m;
        const int rows = get<0>(problem);
        const int col0 = get<1>(block) * BN;
        const auto coords = mma.get_thread_slice(tid).partition_C(
            make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
        auto* shared = reinterpret_cast<float*>(this->storage.values);
        constexpr bool PackBeforeWait = RowTiles <= 64;
        constexpr int m_atoms = decltype(size<1>(shape<0>(acc)))::value;
        constexpr int n_atoms = decltype(size<2>(shape<0>(acc)))::value;
        constexpr int n_fragments = decltype(size<2>(acc))::value;
        constexpr int pair_count = decltype(size<1>(acc))::value * m_atoms * n_fragments * n_atoms;
        __ppu_bfloat162 values[PackBeforeWait ? pair_count : 1];

        CUTLASS_PRAGMA_UNROLL
        for (int mi0 = 0; mi0 < size<1>(acc); ++mi0) {
            CUTLASS_PRAGMA_UNROLL
            for (int mi = 0; mi < size<1>(shape<0>(acc)); ++mi) {
                const int row = get<0>(coords(make_coord(0, mi, 0), mi0, 0));
                float top = 0.f;
                if constexpr (PackBeforeWait) {
                    static_assert(decltype(size<0>(shape<0>(acc)))::value == 2);
                    auto packed_top = __float2bfloat162_rn(0.f);
                    if (row < rows) {
                        CUTLASS_PRAGMA_UNROLL
                        for (int ni0 = 0; ni0 < n_fragments; ++ni0) {
                            CUTLASS_PRAGMA_UNROLL
                            for (int ni = 0; ni < n_atoms; ++ni) {
                                const int slot = ((mi0 * m_atoms + mi) * n_fragments + ni0) * n_atoms + ni;
                                const auto pair = __floats2bfloat162_rn(
                                    float(acc(make_coord(0, mi, ni), mi0, ni0)),
                                    float(acc(make_coord(1, mi, ni), mi0, ni0)));
                                values[slot] = pair;
                                packed_top = __hmax2(packed_top, __habs2(pair));
                            }
                        }
                    }
                    const auto pair = __bfloat1622float2(packed_top);
                    top = fmaxf(pair.x, pair.y);
                } else {
                    if (row < rows) {
                        CUTLASS_PRAGMA_UNROLL
                        for (int ni0 = 0; ni0 < size<2>(acc); ++ni0) {
                            CUTLASS_PRAGMA_UNROLL
                            for (int ni = 0; ni < size<2>(shape<0>(acc)); ++ni) {
                                CUTLASS_PRAGMA_UNROLL
                                for (int v = 0; v < size<0>(shape<0>(acc)); ++v)
                                    top = fmaxf(top, fabsf(float(acc(make_coord(v, mi, ni), mi0, ni0))));
                            }
                        }
                    }
                }
                top = epilogue::quant::warp_amax<4>(top);
                if (tid % 4 == 0 && row < rows)
                    shared[warp_n * BM + row] = top;
            }
        }
        __syncthreads();
        for (int row = tid; row < rows; row += blockDim.x) {
            float top = shared[row];
            CUTLASS_PRAGMA_UNROLL
            for (int wn = 1; wn < warps_n; ++wn)
                top = fmaxf(top, shared[wn * BM + row]);
            maxima_[int64_t(row) * RowTiles + blockIdx.x] = __bfloat16_as_ushort(__float2bfloat16(top));
        }

        // Every resident CTA publishes one tile. All lanes retain their
        // accumulators until the exact row scale can be computed.
        cooperative_groups::this_grid().sync();
        if constexpr (RowTiles == 64 || (RowTiles == 32 && (BM >= 32 || SmallRowWithSubgroups))) {
            constexpr int LanesPerRow = 4;
            constexpr int PacksPerLane = RowTiles / (8 * LanesPerRow);
            const int lane = tid % LanesPerRow;
            for (int row = tid / LanesPerRow; row < rows; row += blockDim.x / LanesPerRow) {
                const auto* src = reinterpret_cast<const uint4*>(maxima_ + int64_t(row) * RowTiles);
                auto pair = __float2bfloat162_rn(0.f);
                CUTLASS_PRAGMA_UNROLL
                for (int p = 0; p < PacksPerLane; ++p) {
                    const auto packed = src[p * LanesPerRow + lane];
                    const auto* parts = reinterpret_cast<const __ppu_bfloat162*>(&packed);
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < 4; ++i)
                        pair = __hmax2(pair, parts[i]);
                }
                uint32_t word;
                __builtin_memcpy(&word, &pair, sizeof(word));
                uint32_t top = max(word & 0xffffu, word >> 16);
                const unsigned mask = __activemask();
                CUTLASS_PRAGMA_UNROLL
                for (int step = LanesPerRow / 2; step > 0; step /= 2)
                    top = max(top, __shfl_xor_sync(mask, top, step));
                if (lane == 0) {
                    const float amax = __uint_as_float(top << 16);
                    const float scale = Quantize::get_scale(amax);
                    shared[row] = Quantize::get_inverse(amax, scale);
                    if (blockIdx.x == 0) this->args.epilogue_args.row_scales[row] = scale;
                }
            }
        } else {
            const int lane = tid % 32;
            for (int row = tid / 32; row < rows; row += blockDim.x / 32) {
                static_assert(RowTiles % 2 == 0);
                uint32_t top_bits = 0;
                const auto* packed = reinterpret_cast<const uint32_t*>(maxima_ + int64_t(row) * RowTiles);
                const auto pair_max = [](uint32_t word) { return max(word & 0xffffu, word >> 16); };
                if constexpr (RowTiles == 256) {
                    const auto words = reinterpret_cast<const uint4*>(packed)[lane];
                    top_bits = max(max(pair_max(words.x), pair_max(words.y)),
                                   max(pair_max(words.z), pair_max(words.w)));
                } else if constexpr (RowTiles == 128) {
                    const auto words = reinterpret_cast<const uint2*>(packed)[lane];
                    top_bits = max(pair_max(words.x), pair_max(words.y));
                } else if constexpr (RowTiles == 32) {
                    top_bits = maxima_[int64_t(row) * RowTiles + lane];
                } else {
                    CUTLASS_PRAGMA_UNROLL
                    for (int pair = lane; pair < RowTiles / 2; pair += 32) {
                        const auto word = packed[pair];
                        top_bits = max(top_bits, max(word & 0xffffu, word >> 16));
                    }
                }
                const float top = __uint_as_float(__reduce_max_sync(0xffffffffu, top_bits) << 16);
                if (lane == 0) {
                    const float scale = Quantize::get_scale(top);
                    shared[row] = Quantize::get_inverse(top, scale);
                    if (blockIdx.x == 0) this->args.epilogue_args.row_scales[row] = scale;
                }
            }
        }
        __syncthreads();
        CUTLASS_PRAGMA_UNROLL
        for (int mi0 = 0; mi0 < size<1>(acc); ++mi0) {
            CUTLASS_PRAGMA_UNROLL
            for (int mi = 0; mi < size<1>(shape<0>(acc)); ++mi) {
                const int row = get<0>(coords(make_coord(0, mi, 0), mi0, 0));
                if (row >= rows) continue;
                auto* output = this->args.ptr_D + int64_t(row) * get<0>(this->args.dD) + col0;
                const float inverse = shared[row];
                CUTLASS_PRAGMA_UNROLL
                for (int ni0 = 0; ni0 < size<2>(acc); ++ni0) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int ni = 0; ni < size<2>(shape<0>(acc)); ++ni) {
                        const auto p0 = make_coord(0, mi, ni);
                        const auto p1 = make_coord(1, mi, ni);
                        const int col = get<1>(coords(p0, mi0, ni0));
                        __ppu_bfloat162 pair;
                        if constexpr (PackBeforeWait) {
                            const int slot = ((mi0 * m_atoms + mi) * n_fragments + ni0) * n_atoms + ni;
                            pair = values[slot];
                        } else {
                            pair = __floats2bfloat162_rn(float(acc(p0, mi0, ni0)), float(acc(p1, mi0, ni0)));
                        }
                        const uint16_t packed = Quantize::cast_pair(__bfloat1622float2(pair), inverse);
                        *reinterpret_cast<uint16_t*>(output + col) = packed;
                    }
                }
            }
        }
    }
private:
    uint16_t* maxima_;
};

// After the GEMM grid barrier, one warp owns each contiguous BF16 token row.
template <int Heads, int HeadDim, bool AlignedOutput, bool StripeRows, class Quantize>
CUTLASS_DEVICE void finish_buffered_einsum_rows(const cutlass::bfloat16_t* buffer, void* out,
                                               float* row_scales, int tokens) {
    constexpr int64_t Width = int64_t(Heads) * HeadDim;
    static_assert(Width > 0);
    const int lane = threadIdx.x % 32;
    const int warps = blockDim.x / 32;
    constexpr bool vectorized = AlignedOutput && HeadDim % 2 == 0 && Width <= 8192 && Width % 256 == 0;
    const int warp = threadIdx.x / 32;
    const int first = StripeRows && vectorized ? blockIdx.x + warp * gridDim.x : blockIdx.x * warps + warp;
    for (int token = first; token < tokens; token += gridDim.x * warps) {
        const int64_t offset = int64_t(token) * Width;
        if constexpr (vectorized) {
            constexpr int packs = Width / (32 * 8);
            const auto* input = reinterpret_cast<const uint4*>(buffer + offset);
            auto* output = reinterpret_cast<uint2*>(static_cast<uint8_t*>(out) + offset);
            uint4 values[packs];
            auto maximum = __float2bfloat162_rn(0.f);
            CUTLASS_PRAGMA_UNROLL
            for (int p = 0; p < packs; ++p) {
                values[p] = input[p * 32 + lane];
                const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&values[p]);
                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < 4; ++j)
                    maximum = __hmax2(maximum, __habs2(pairs[j]));
            }
            const float2 pair = __bfloat1622float2(maximum);
            const float maximum_component = fmaxf(pair.x, pair.y);
            const float amax = StripeRows ? einsum_warp_amax(maximum_component)
                                          : epilogue::quant::warp_amax(maximum_component);
            const float scale = Quantize::get_scale(amax);
            const float inverse = Quantize::get_inverse(amax, scale);
            if (lane == 0) row_scales[token] = scale;

            CUTLASS_PRAGMA_UNROLL
            for (int p = 0; p < packs; ++p) {
                const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&values[p]);
                uint2 result;
                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < 2; ++j) {
                    const float2 lo = __bfloat1622float2(pairs[j * 2]);
                    const float2 hi = __bfloat1622float2(pairs[j * 2 + 1]);
                    reinterpret_cast<uint32_t*>(&result)[j] = Quantize::cast_pack(lo, hi, inverse);
                }
                output[p * 32 + lane] = result;
            }
        } else {
            const auto* row = buffer + int64_t(token) * Heads * (int64_t(HeadDim) + HeadDim % 2);
            auto value = [&](int64_t col) { return float(row[col + (HeadDim % 2) * (col / HeadDim)]); };
            float maximum = 0.f;
            for (int64_t col = lane; col < Width; col += 32)
                maximum = fmaxf(maximum, fabsf(value(col)));
            const float amax = epilogue::quant::warp_amax(maximum);
            const float scale = Quantize::get_scale(amax);
            if (lane == 0) row_scales[token] = scale;
            const float inverse = Quantize::get_inverse(amax, scale);
            auto* output = static_cast<decltype(Quantize::cast(0.f, 0.f))*>(out) + offset;
            for (int64_t col = lane; col < Width; col += 32)
                output[col] = Quantize::cast(value(col), inverse);
        }
    }
}

template <int Heads, int HeadDim, bool AlignedOutput, bool ShareRows, bool StripeRows, class Quantize, int RowThreads = 128>
CUTLASS_DEVICE void finish_buffered_einsum_rows(const cutlass::bfloat16_t* buffer, void* out,
                                                float* row_scales, int tokens, float* warp_amax) {
    constexpr int64_t Width = int64_t(Heads) * HeadDim;
    constexpr bool wide_row = Width > 8192 && Width <= 16384;
    if constexpr ((!ShareRows && !wide_row) || !AlignedOutput || HeadDim % 2 != 0 || Width > 16384 || Width % 1024 != 0) {
        finish_buffered_einsum_rows<Heads, HeadDim, AlignedOutput, StripeRows, Quantize>(buffer, out, row_scales, tokens);
    } else {
        constexpr int row_threads = RowThreads;
        constexpr int row_warps = row_threads / 32;
        if (wide_row && blockDim.x % row_threads != 0) {
            finish_buffered_einsum_rows<Heads, HeadDim, AlignedOutput, false, Quantize>(buffer, out, row_scales, tokens);
            return;
        }
        constexpr int packs = Width / (row_threads * 8);
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int group = threadIdx.x / row_threads, rank = threadIdx.x % row_threads;
        const int rows_per_cta = blockDim.x / row_threads;
        const int step = gridDim.x * rows_per_cta;
        const int first = StripeRows ? blockIdx.x : blockIdx.x * rows_per_cta;
        const int row_stride = StripeRows ? gridDim.x : 1;
        for (int base = first; base < tokens; base += step) {
            const int token = base + group * row_stride;
            uint4 values[packs];
            auto maximum = __float2bfloat162_rn(0.f);
            if (token < tokens) {
                const auto* input = reinterpret_cast<const uint4*>(buffer + int64_t(token) * Width);
                CUTLASS_PRAGMA_UNROLL
                for (int p = 0; p < packs; ++p) {
                    values[p] = input[p * row_threads + rank];
                    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&values[p]);
                    CUTLASS_PRAGMA_UNROLL
                    for (int j = 0; j < 4; ++j)
                        maximum = __hmax2(maximum, __habs2(pairs[j]));
                }
            }
            const float2 pair = __bfloat1622float2(maximum);
            const float maximum_component = fmaxf(pair.x, pair.y);
            const float local_amax = StripeRows ? einsum_warp_amax(maximum_component)
                                                : epilogue::quant::warp_amax(maximum_component);
            if (lane == 0) warp_amax[warp] = local_amax;
            __syncthreads();
            const float amax = epilogue::quant::warp_amax<row_warps>(
                warp_amax[group * row_warps + lane % row_warps]);
            if (token < tokens) {
                const float scale = Quantize::get_scale(amax);
                const float inverse = Quantize::get_inverse(amax, scale);
                if (rank == 0) row_scales[token] = scale;
                auto* output = reinterpret_cast<uint2*>(static_cast<uint8_t*>(out) + int64_t(token) * Width);
                CUTLASS_PRAGMA_UNROLL
                for (int p = 0; p < packs; ++p) {
                    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&values[p]);
                    uint2 result;
                    CUTLASS_PRAGMA_UNROLL
                    for (int j = 0; j < 2; ++j) {
                        const float2 lo = __bfloat1622float2(pairs[j * 2]);
                        const float2 hi = __bfloat1622float2(pairs[j * 2 + 1]);
                        reinterpret_cast<uint32_t*>(&result)[j] = Quantize::cast_pack(lo, hi, inverse);
                    }
                    output[p * row_threads + rank] = result;
                }
            }
            if (base + step < tokens) __syncthreads();
        }
    }
}

} // namespace deep_gemm
