#pragma once

#include <cstdint>
#include <deep_gemm/common/api_cooperative_groups.cuh>
#include <deep_gemm/common/token_fp8_scale.cuh>

#include <cute/numeric/numeric_types.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/algorithm/ppu_copy.hpp>
#include <cute/arch/copy_ppu0015_aiu.hpp>
#include <cute/ppu_tensor_mix.hpp>
#include <cute/atom/copy_traits_ppu0015_aiu.hpp>
#include <cute/atom/mma_traits_ppu0015.hpp>
#include <cute/ppu_util.hpp>
#include <cutlass/float8.h>
#include <deep_gemm/epilogue/activation_quant_ops.cuh>

namespace deep_gemm::v41f_projection {

using ProjectionFp8 = cutlass::float_e4m3_t;
using ProjectionBf16 = cutlass::bfloat16_t;

// FP8 K128 occupies one 128-byte AIU swizzle tile.
template <int Rows, int StageBytes, bool Swap>
struct ProjectionOperand {
    using Aiu = cute::PPU0015_AIU_LOAD<cute::Int<Rows * 128 * 8>, ProjectionFp8,
                                      false, Rows, 128, true>;
    using G2S = decltype(cute::make_tiled_copy(cute::Copy_Atom<Aiu, ProjectionFp8>{},
        cute::Layout<cute::Shape<cute::_1, cute::_1>, cute::Stride<cute::_1, cute::_1>>{},
        cute::Layout<cute::Shape<cute::Int<Rows>, cute::Int<128>>>{}));
    using S2R = cute::Copy_Atom<
        cute::PPU0015_TSM_LD_SWZL_SmemStageStride<ProjectionFp8, Rows, 128, Swap, false, StageBytes>,
        ProjectionFp8>;
    using SmemAtom = cute::Layout<cute::Shape<cute::Int<Rows>, cute::Int<128>>,
                                  cute::Stride<cute::_1, cute::Int<Rows>>>;
};

enum class OColumnPartition { Full, Left, Right, MainRows, LastRows, WideCol0, WideCol1, WideCol2, WideCol3 };

template <int BM, int BN, int BK, int WM, int WN, int S,
          bool Prefetch = false, bool ColumnWarpsFirst = false, bool CountedBarrier = false,
          bool ExtraWeightStage = false, bool PairedWarps = false,
          bool SplitLastRows = false, int StagePadding = 0>
struct ProjectionTile {
    static constexpr int M = BM, N = BN, K = BK, Stages = S;
    static constexpr int MainM = SplitLastRows ? BM - 16 : BM;
    static_assert(BK == 128 && MainM % WM == 0 && BN % WN == 0 && S >= 2);
    static constexpr int WarpsM = MainM / WM, WarpsN = BN / WN;
    static constexpr int MainThreads = 32 * WarpsM * (PairedWarps ? 2 : WarpsN);
    static constexpr int ThreadNum = MainThreads + (SplitLastRows ? 32 : 0);
    static_assert(!PairedWarps || (BM == 384 && BN == 144 && WM == 48 && CountedBarrier));
    static_assert(!SplitLastRows || (BM == 256 && BN == 144 && WM == 48 && WN == 48 && CountedBarrier));
    static constexpr bool PrefetchNext = Prefetch;
    static constexpr bool ColumnsFirst = ColumnWarpsFirst;
    static constexpr bool DeepWeights = ExtraWeightStage;
    static constexpr int PrefillStages = S - 1;
    static constexpr int BOffset = BM * BK * (Prefetch ? 1 : S);
    static constexpr int AStageBytes = (Prefetch ? BM + BN : BM) * BK + StagePadding;
    static constexpr int BStageBytes = (Prefetch ? BM + BN : BN) * BK + StagePadding;

    using WarpShape = cute::Shape<cute::Int<WarpsM>, cute::Int<WarpsN>, cute::_1>;
    using WarpLayout = cute::conditional_t<ColumnWarpsFirst,
        cute::Layout<WarpShape, cute::Stride<cute::Int<WarpsN>, cute::_1, cute::Int<WarpsM * WarpsN>>>,
        cute::Layout<WarpShape>>;
    using Mma = cute::TiledMMA<cute::MMA_Atom<cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        WarpLayout, cute::Tile<cute::Int<WarpsM * 16>, cute::Int<WarpsN * 16>, cute::_32>>;
    using A = ProjectionOperand<BM, AStageBytes, false>;
    using B = ProjectionOperand<BN, BStageBytes, true>;

    CUTLASS_DEVICE static void barrier() {
        if constexpr (CountedBarrier)
            __ppu_barrier_sync(3, ThreadNum);
        else
            __syncthreads();
    }
};

template <class Config, int K, int N, int ARow, int DRow, int ScaleRowStride>
class ProjectionPipeline {
    using Fp8 = ProjectionFp8;
    using Bf16 = ProjectionBf16;
    using A = typename Config::A;
    using B = typename Config::B;
    static constexpr int BM = Config::M, BN = Config::N, BK = Config::K;
    static constexpr int Stages = Config::Stages, KTiles = K / BK;
    static_assert(K % BK == 0 && KTiles >= Stages);
    static constexpr bool DeepWeights = Config::DeepWeights;
    static constexpr int WeightStages = Stages + int(DeepWeights);
    static_assert(!DeepWeights || (Stages == 2 && KTiles == 32 && !Config::PrefetchNext));
    static_assert(N % 16 == 0 && BN % 16 == 0);
    static constexpr int AStageBytes = Config::AStageBytes;
    static constexpr int BStageBytes = Config::BStageBytes;

    typename A::G2S copy_a;
    typename B::G2S copy_b;
    char* smem;
    int warp;

    template <class Atom, int Rows, int StageBytes, int RingSize>
    CUTLASS_DEVICE static auto shared_tile(char* base) {
        using namespace cute;
        const auto layout = typename Atom::SmemAtom{};
        return make_tensor(make_smem_ptr(reinterpret_cast<Fp8*>(base)),
            make_layout(make_shape(Int<Rows>{}, Int<BK>{}, Int<RingSize>{}),
                        make_stride(stride<0>(layout), stride<1>(layout), Int<StageBytes>{})));
    }

    // Two warps cover a 48x144 output patch. For each 16-row atom the
    // boundary is at column 80, except for the final atom, where it is at 64.
    using AtomMma = cute::TiledMMA<cute::MMA_Atom<cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>, cute::Tile<cute::_16, cute::_16, cute::_32>>;

    template <OColumnPartition Part>
    static constexpr bool kFull = Part == OColumnPartition::Full || Part == OColumnPartition::MainRows;

    template <OColumnPartition Part>
    static constexpr bool kWideCols = Part >= OColumnPartition::WideCol0;

    template <OColumnPartition Part>
    static constexpr int kWideCol = kWideCols<Part>
        ? static_cast<int>(Part) - static_cast<int>(OColumnPartition::WideCol0) : 0;

    template <OColumnPartition Part>
    using OutputMma = cute::conditional_t<kFull<Part>, typename Config::Mma, AtomMma>;

    template <OColumnPartition Part>
    CUTLASS_DEVICE static constexpr bool skip_output_atom(int row, int col) {
        // The four 64x80 warp tiles overlap by one 16-column atom.
        // Assign the shared column by row so each warp computes 17 atoms.
        if constexpr (kWideCols<Part>) {
            constexpr int c = kWideCol<Part>;
            return (col == 0 && c != 0 && row < c) || (col == 4 && c != 3 && row > c);
        }
        if constexpr (Part == OColumnPartition::Left)
            return row == 2 && col == 4;
        if constexpr (Part == OColumnPartition::Right)
            return row < 2 && col == 0;
        return false;
    }

    CUTLASS_DEVICE float* a_scale_stage(int stage) const {
        return reinterpret_cast<float*>(smem + stage * AStageBytes);
    }

    CUTLASS_DEVICE float* b_scale_stage(int stage) const {
        return reinterpret_cast<float*>(smem + Config::BOffset + stage * BStageBytes);
    }

public:
    struct Tile {
        const Fp8* a;
        const Fp8* b;
        const float* sa;
        const float* sb;
        Bf16* out;
        int row;
        int col;
    };

    CUTLASS_DEVICE ProjectionPipeline(int m, char* shared)
        : smem(shared), warp(cutlass::canonical_warp_idx_sync()) {
        using namespace cute;
        copy_a.desc_.template init<Fp8, false, BM, BK>(
            nullptr, m, K, make_stride(int64_t(ARow), _1{}, int64_t(0)));
        copy_b.desc_.template init<Fp8, false, BN, BK>(
            nullptr, N, K, make_stride(int64_t(K), _1{}, int64_t(0)));
    }

    CUTLASS_DEVICE auto operands(const Tile& tile, int rows) const {
        using namespace cute;
        const auto a = make_tensor(make_gmem_ptr(tile.a), make_shape(rows, Int<K>{}),
                                   make_stride(int64_t(ARow), _1{}));
        const auto b = make_tensor(make_gmem_ptr(tile.b), make_shape(Int<N>{}, Int<K>{}),
                                   make_stride(int64_t(K), _1{}));
        const auto a_tile = local_tile(make_mix_tensor_like(a),
            make_shape(Int<BM>{}, Int<BK>{}), make_coord(tile.row / BM, _));
        const auto b_tile = local_tile(make_mix_tensor_like(b),
            make_shape(Int<BN>{}, Int<BK>{}), make_coord(tile.col / BN, _));
        const auto copy_slice_a = copy_a.get_slice(threadIdx.x);
        const auto copy_slice_b = copy_b.get_slice(threadIdx.x);
        return make_tuple(copy_slice_a.partition_S(a_tile), copy_slice_b.partition_S(b_tile),
            copy_slice_a.partition_D(shared_tile<A, BM, AStageBytes, Stages>(smem)),
            copy_slice_b.partition_D(shared_tile<B, BN, BStageBytes, WeightStages>(smem + Config::BOffset)));
    }

    template <class Operands>
    CUTLASS_DEVICE void load(const Operands& operands, int k, int stage) {
        using namespace cute;
        // The 448-row O tiles issue A and B from the same warp.
        constexpr bool split_aiu = (BM != 256 || BN != 256) && !(K == 8192 && BM == 448);
        copy_aiu<split_aiu>(
            copy_a, get<0>(operands)(_, _, _, k), get<2>(operands)(_, _, _, stage),
            copy_b, get<1>(operands)(_, _, _, k), get<3>(operands)(_, _, _, stage), warp);
    }

    template <class Operands>
    CUTLASS_DEVICE void prefill(const Operands& operands, int stage) {
        #pragma unroll
        for (int k = 0; k < Stages - 1; ++k) {
            load(operands, k, (stage + k) % Stages);
            cute::cp_async_fence();
        }
    }

    template <bool Weight, class Operands>
    CUTLASS_DEVICE void prefill_o_operand(const Operands& operands) {
        using namespace cute;
        static_assert(Config::PrefetchNext);
        #pragma unroll
        for (int k = 0; k < Config::PrefillStages; ++k) {
            if constexpr (Weight) {
                if (warp == 1)
                    copy(copy_b, get<1>(operands)(_, _, _, k), get<3>(operands)(_, _, _, k));
            } else {
                if (warp == 0)
                    copy(copy_a, get<0>(operands)(_, _, _, k), get<2>(operands)(_, _, _, k));
            }
            cp_async_fence();
        }
    }

    CUTLASS_DEVICE void load_scales(const Tile& tile, int rows, int stage) const {
        using CopyScale = cute::PPU_CP_ASYNC_CACHEREADONLY<float>;
        auto* sa = a_scale_stage(stage);
        auto* sb = b_scale_stage(stage);
        #pragma unroll
        for (int i = threadIdx.x; i < BM; i += Config::ThreadNum)
            if (tile.row + i < rows)
                CopyScale::copy(tile.sa[int64_t(tile.row + i) * ScaleRowStride], sa[i]);
        #pragma unroll
        for (int i = threadIdx.x; i < BN; i += Config::ThreadNum)
            if (N % BN == 0 || tile.col + i < N)
                CopyScale::copy(tile.sb[tile.col + i], sb[i]);
    }

    template <OColumnPartition Part = OColumnPartition::Full, class Operands>
    CUTLASS_DEVICE auto multiply(const Operands& operands, const Tile& tile, int rows, int stage) {
        using namespace cute;
        const auto load_a = [&](int k, int slot) {
            copy(copy_a, get<0>(operands)(_, _, _, k), get<2>(operands)(_, _, _, slot));
        };
        const auto load_b = [&](int k, int slot) {
            copy(copy_b, get<1>(operands)(_, _, _, k), get<3>(operands)(_, _, _, slot));
        };
        if constexpr (DeepWeights) {
            if (warp == 0) {
                #pragma unroll
                for (int k = 0; k < Stages; ++k) {
                    load_a(k, k);
                    cp_async_fence();
                }
            } else if (warp == 1) {
                #pragma unroll
                for (int k = 0; k < WeightStages; ++k) {
                    load_b(k, k);
                    cp_async_fence();
                }
            }
        } else {
            if constexpr (!Config::PrefetchNext)
                prefill(operands, stage);
            load(operands, Stages - 1, (stage + Stages - 1) % Stages);
            cp_async_fence();
        }

        constexpr bool LastRows = Part == OColumnPartition::LastRows;
        constexpr int WarpRows = kWideCols<Part> ? 64 : (kFull<Part> ? Config::MainM : (LastRows ? 16 : 48));
        constexpr int WarpCols = kFull<Part> || LastRows ? BN : 80;
        const int row_offset = kWideCols<Part> ? (warp % 4) * WarpRows :
            (kFull<Part> ? 0 : (LastRows ? Config::MainM : (warp % Config::WarpsM) * WarpRows));
        constexpr int col_offset = kWideCols<Part> ? kWideCol<Part> * 64 : (Part == OColumnPartition::Right ? 64 : 0);
        const auto shared_a = shared_tile<A, WarpRows, AStageBytes, Stages>(smem + row_offset * BK);
        const auto shared_b = shared_tile<B, WarpCols, BStageBytes, WeightStages>(smem + Config::BOffset + col_offset * BK);
        const OutputMma<Part> mma;
        const auto thread_mma = mma.get_thread_slice(kFull<Part> ? threadIdx.x : threadIdx.x % 32);
        auto regs_a = thread_mma.partition_fragment_A(shared_a(_, _, 0));
        auto regs_b = thread_mma.partition_fragment_B(shared_b(_, _, 0));
        auto accum = partition_fragment_C(mma, make_shape(Int<WarpRows>{}, Int<WarpCols>{}));
        clear(accum);

        const auto copy_s2r_a = make_tiled_copy_A(typename A::S2R{}, mma);
        const auto copy_s2r_b = make_tiled_copy_B(typename B::S2R{}, mma);
        const auto slice_index = [&] {
            if constexpr (kFull<Part>)
                return warp * 32;
            else
                return Int<0>{};
        }();
        const auto slice_a = copy_s2r_a.get_thread_slice(slice_index);
        const auto slice_b = copy_s2r_b.get_thread_slice(slice_index);
        const auto src_a = slice_a.partition_S(make_mix_tensor_like(shared_a));
        const auto src_b = slice_b.partition_S(make_mix_tensor_like(shared_b));
        auto dst_a = slice_a.retile_D(regs_a);
        auto dst_b = slice_b.retile_D(regs_b);
        constexpr int Steps = decltype(size<2>(dst_a))::value;
        constexpr int MmasPerStep = decltype(size<2>(regs_a))::value / Steps;
        static_assert(Steps >= 2);

        if constexpr (DeepWeights) {
            if (warp == 0)
                cp_async_wait<Stages - 1>();
            else if (warp == 1)
                cp_async_wait<WeightStages - 1>();
        } else {
            cp_async_wait<Stages - 1>();
        }
        Config::barrier();
        copy(copy_s2r_a, src_a(_, _, Int<0>{}, stage), dst_a(_, _, Int<0>{}));
        copy(copy_s2r_b, src_b(_, _, Int<0>{}, stage), dst_b(_, _, Int<0>{}));

        // Reuse the first stage released during the drain for row and channel scales.
        const int scale_stage = (stage + KTiles) % Stages;
        int b_stage = stage;
        const auto multiply_stage = [&](int k, auto final) {
            for_each(make_int_sequence<Steps>{}, [&](auto step) {
                constexpr int NextStep = (decltype(step)::value + 1) % Steps;
                if constexpr (!decltype(final)::value || decltype(step)::value != Steps - 1) {
                    copy(copy_s2r_a, src_a(_, _, Int<NextStep>{}, stage), dst_a(_, _, Int<NextStep>{}));
                    copy(copy_s2r_b, src_b(_, _, Int<NextStep>{}, DeepWeights ? b_stage : stage), dst_b(_, _, Int<NextStep>{}));
                }
                #pragma unroll
                for (int i = 0; i < MmasPerStep; ++i) {
                    const int atom = step * MmasPerStep + i;
                    if constexpr (kFull<Part>) {
                        gemm(mma, accum, regs_a(_, _, atom), regs_b(_, _, atom), accum);
                    } else {
                        const auto a = regs_a(_, _, atom);
                        const auto b = regs_b(_, _, atom);
                        constexpr int RowAtoms = decltype(size<1>(a))::value;
                        constexpr int ColAtoms = decltype(size<1>(b))::value;
                        for_each(make_int_sequence<ColAtoms>{}, [&](auto col) {
                            constexpr int n = decltype(col)::value;
                            for_each(make_int_sequence<RowAtoms>{}, [&](auto row) {
                                constexpr int i = decltype(row)::value;
                                constexpr int m = n % 2 ? RowAtoms - 1 - i : i;
                                if constexpr (!skip_output_atom<Part>(m, n))
                                    gemm(mma, accum(_, m, n), a(_, m), b(_, n), accum(_, m, n));
                            });
                        });
                    }
                }
                if constexpr (decltype(step)::value == Steps - 2) {
                    if constexpr (!decltype(final)::value) {
                        if constexpr (DeepWeights) {
                            if (k < KTiles - 2) {
                                // Each issuer waits for the next tile of its own operand.
                                if (warp == 0)
                                    cp_async_wait<Stages - 2>();
                                else if (warp == 1)
                                    cp_async_wait<WeightStages - 2>();
                                Config::barrier();
                                if (warp == 0) {
                                    load_a(k + Stages, stage);
                                    cp_async_fence();
                                } else if (warp == 1) {
                                    if (k + WeightStages < KTiles)
                                        load_b(k + WeightStages, b_stage);
                                    cp_async_fence();
                                }
                            } else {
                                cp_async_wait<0>();
                                Config::barrier();
                                // The last K tile reads stage 1 of each operand.
                                load_scales(tile, rows, scale_stage);
                                cp_async_fence();
                            }
                            b_stage = b_stage + 1 == WeightStages ? 0 : b_stage + 1;
                        } else {
                            cp_async_wait<Stages - 2>();
                            Config::barrier();
                            if (k + Stages < KTiles)
                                load(operands, k + Stages, stage);
                            else if (k + Stages == KTiles)
                                load_scales(tile, rows, scale_stage);
                            cp_async_fence();
                        }
                    }
                    stage = stage + 1 == Stages ? 0 : stage + 1;
                }
            });
        };
        if constexpr (DeepWeights) {
            #pragma unroll 1
            for (int k = 0; k < KTiles - 1; ++k)
                multiply_stage(k, Int<0>{});
            multiply_stage(KTiles - 1, Int<1>{});
        } else {
            multiply_stage(0, Int<0>{});
            #pragma unroll 1
            for (int k = 1; k < KTiles; ++k)
                multiply_stage(k, Int<0>{});
        }
        return accum;
    }

    CUTLASS_DEVICE static constexpr int scale_stage(int first_stage) {
        return (first_stage + KTiles) % Stages;
    }

    template <class O>
    CUTLASS_DEVICE static constexpr bool can_prefetch_o() {
        // The host reserves at least the Wv tile footprint. Only the O weights
        // are prefetched while the Wv epilogue still reads both scale arrays.
        constexpr int Capacity = (BM + BN) * BK * Stages;
        constexpr int RowBegin = scale_stage(0) * AStageBytes;
        constexpr int ChannelBegin = Config::BOffset + scale_stage(0) * BStageBytes;
        constexpr int RowEnd = RowBegin + BM * sizeof(float);
        constexpr int ChannelEnd = ChannelBegin + BN * sizeof(float);
        for (int i = 0; i < O::PrefillStages; ++i) {
            const int begin = O::BOffset + i * O::BStageBytes;
            const int end = begin + O::N * O::K;
            if (end > Capacity || (begin < RowEnd && end > RowBegin) ||
                (begin < ChannelEnd && end > ChannelBegin))
                return false;
        }
        return true;
    }

    template <int RowTiles, int PartialRows, int Fp32Maxima, bool FullRows, class PrefetchO>
    CUTLASS_DEVICE void register_row_quant(const Tile& tile, int rows, bool active, int producer, Fp8* fp8,
                                         float* scales, uint16_t* partial_max, PrefetchO prefetch_o) {
        using namespace cute;
        static_assert((RowTiles == 16 || RowTiles == 32) && !Config::PrefetchNext);
        static_assert(BM % 8 == 0 && BM <= Config::ThreadNum);
        static_assert(PartialRows == 1 || (RowTiles == 32 && BM % PartialRows == 0));
        const int tid = threadIdx.x;
        const auto partial_offset = [](int row, int col) {
            if constexpr (PartialRows == 1)
                return row * RowTiles + col;
            // Preserve each group of eight producers for the 16-byte loads.
            return row / PartialRows * (PartialRows * RowTiles) +
                   col / 8 * (PartialRows * 8) + row % PartialRows * 8 + col % 8;
        };
        const typename Config::Mma mma;
        const auto coords = mma.get_thread_slice(tid).partition_C(
            make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
        static_assert(decltype(size<0>(shape<0>(coords)))::value == 2);
        constexpr int outer_m = decltype(size<1>(coords))::value;
        constexpr int inner_m = decltype(size<1>(shape<0>(coords)))::value;
        constexpr int outer_n = decltype(size<2>(coords))::value;
        constexpr int inner_n = decltype(size<2>(shape<0>(coords)))::value;
        uint32_t pairs[outer_m][inner_m][outer_n][inner_n];
        auto* shared = reinterpret_cast<float*>(smem);
        // Keep the FP32 maxima disjoint from the Wv row scales in stage zero.
        static_assert(Fp32Maxima == 0 || (1 + Config::WarpsN) * BM * sizeof(float) <= AStageBytes);
        auto* maxima = shared + (Fp32Maxima > 0 ? BM : 0);
        if (active) {
            const auto operands_ = operands(tile, rows);
            const auto accum = multiply(operands_, tile, rows, 0);
            cp_async_wait<0>();
            Config::barrier();
            prefetch_o();
            const auto* sa = a_scale_stage(scale_stage(0));
            const auto* sb = b_scale_stage(scale_stage(0));
            float lane_max[outer_m][inner_m];
            #pragma unroll
            for (int wm = 0; wm < outer_m; ++wm) {
                #pragma unroll
                for (int mm = 0; mm < inner_m; ++mm) {
                    const int row = get<0>(coords(make_coord(0, mm, 0), wm, 0));
                    uint32_t packed_max = 0;
                    float maximum = 0.0f, second = 0.0f;
                    const float row_scale = FullRows || tile.row + row < rows ? sa[row] : 0.0f;
                    #pragma unroll
                    for (int wn = 0; wn < outer_n; ++wn) {
                        #pragma unroll
                        for (int nn = 0; nn < inner_n; ++nn) {
                            const auto p0 = make_coord(0, mm, nn);
                            const auto p1 = make_coord(1, mm, nn);
                            const int col = get<1>(coords(p0, wm, wn));
                            const float lo = accum(p0, wm, wn) * row_scale * sb[col];
                            const float hi = accum(p1, wm, wn) * row_scale * sb[col + 1];
                            const uint32_t bits = epilogue::quant::bf16_pair(lo, hi);
                            pairs[wm][mm][wn][nn] = bits;
                            if constexpr (Fp32Maxima > 0) {
                                maximum = fmaxf(maximum, fabsf(lo));
                                if constexpr (Fp32Maxima == 2)
                                    second = fmaxf(second, fabsf(hi));
                                else
                                    maximum = fmaxf(maximum, fabsf(hi));
                            } else {
                                packed_max = __vmaxu2(packed_max, bits & 0x7fff7fffu);
                            }
                        }
                    }
                    if constexpr (Fp32Maxima > 0) {
                        if constexpr (Fp32Maxima == 2)
                            maximum = fmaxf(maximum, second);
                    } else {
                        const uint32_t top = max(packed_max & 0xffffu, packed_max >> 16);
                        maximum = __uint_as_float(top << 16);
                        if (top > 0x7f80u) {
                            maximum = 0;
                            #pragma unroll
                            for (int wn = 0; wn < outer_n; ++wn) {
                                #pragma unroll
                                for (int nn = 0; nn < inner_n; ++nn) {
                                    const uint32_t bits = pairs[wm][mm][wn][nn];
                                    maximum = fmaxf(maximum, fabsf(__uint_as_float(bits << 16)));
                                    maximum = fmaxf(maximum, fabsf(__uint_as_float(bits & 0xffff0000u)));
                                }
                            }
                        }
                    }
                    lane_max[wm][mm] = epilogue::quant::warp_amax<4>(maximum);
                }
            }
            // The packed path reuses the row scales' space for its maxima.
            if constexpr (Fp32Maxima == 0)
                Config::barrier();
            const int warp_n = Config::ColumnsFirst ? warp % Config::WarpsN : warp / Config::WarpsM;
            if (tid % 4 == 0) {
                #pragma unroll
                for (int wm = 0; wm < outer_m; ++wm) {
                    #pragma unroll
                    for (int mm = 0; mm < inner_m; ++mm) {
                        const int row = get<0>(coords(make_coord(0, mm, 0), wm, 0));
                        maxima[warp_n * BM + row] = lane_max[wm][mm];
                    }
                }
            }
            Config::barrier();
            if (tid < BM && (FullRows || tile.row + tid < rows)) {
                float top = maxima[tid];
                #pragma unroll
                for (int wn = 1; wn < Config::WarpsN; ++wn)
                    top = fmaxf(top, maxima[wn * BM + tid]);
                // BF16 rounding is monotone on nonnegative values, so round once per row.
                if constexpr (Fp32Maxima > 0)
                    partial_max[partial_offset(tile.row + tid, producer)] = epilogue::quant::bf16_pair(top, top) >> 16;
                else
                    partial_max[partial_offset(tile.row + tid, producer)] = __float_as_uint(top) >> 16;
            }
        } else {
            prefetch_o();
        }
        sail::cooperative_groups::this_grid().sync();
        if (!active)
            return;

        // Four neighboring lanes reduce the column tiles for each row.
        const int lane = tid % 4;
        #pragma unroll
        for (int row = tid / 4; row < BM; row += Config::ThreadNum / 4) {
            const int token = tile.row + row;
            uint32_t pair_max = 0;
            if (FullRows || token < rows) {
                if constexpr (RowTiles == 32) {
                    const uint4 v = *reinterpret_cast<const uint4*>(partial_max + partial_offset(token, lane * 8));
                    pair_max = __vmaxu2(__vmaxu2(v.x, v.y), __vmaxu2(v.z, v.w));
                } else {
                    const uint2 v = reinterpret_cast<const uint2*>(partial_max + token * RowTiles)[lane];
                    pair_max = __vmaxu2(v.x, v.y);
                }
            }
            uint32_t top = max(pair_max & 0xffffu, pair_max >> 16);
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 1, 4));
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 2, 4));
            if (lane == 0 && (FullRows || token < rows)) {
                float scale, inverse;
                compute_token_fp8_scale(__uint_as_float(top << 16), scale, inverse);
                if (producer == 0)
                    scales[token] = scale;
                shared[row] = inverse;
            }
        }
        Config::barrier();
        auto* out = fp8 + int64_t(tile.row) * DRow + producer * BN;
        #pragma unroll
        for (int wm = 0; wm < outer_m; ++wm) {
            #pragma unroll
            for (int mm = 0; mm < inner_m; ++mm) {
                const int output_row = get<0>(coords(make_coord(0, mm, 0), wm, 0));
                if (!FullRows && tile.row + output_row >= rows)
                    continue;
                const float inverse = shared[output_row];
                #pragma unroll
                for (int wn = 0; wn < outer_n; ++wn) {
                    #pragma unroll
                    for (int nn = 0; nn < inner_n; ++nn) {
                        const int col = get<1>(coords(make_coord(0, mm, nn), wm, wn));
                        const uint32_t bits = pairs[wm][mm][wn][nn];
                        const uint16_t value = epilogue::quant::fp8_pair(
                            __uint_as_float(bits << 16) * inverse,
                            __uint_as_float(bits & 0xffff0000u) * inverse);
                        *reinterpret_cast<uint16_t*>(out + int64_t(output_row) * DRow + col) = value;
                    }
                }
            }
        }
    }

    template <OColumnPartition Part = OColumnPartition::Full, class Accum>
    CUTLASS_DEVICE void store(const Accum& acc, const Tile& tile, int rows, int stage) const {
        using namespace cute;
        const auto sa = a_scale_stage(stage);
        const auto sb = b_scale_stage(stage);
        constexpr bool LastRows = Part == OColumnPartition::LastRows;
        constexpr int WarpRows = kWideCols<Part> ? 64 : (kFull<Part> ? Config::MainM : (LastRows ? 16 : 48));
        constexpr int WarpCols = kFull<Part> || LastRows ? BN : 80;
        const int row_offset = kWideCols<Part> ? (warp % 4) * WarpRows :
            (kFull<Part> ? 0 : (LastRows ? Config::MainM : (warp % Config::WarpsM) * WarpRows));
        constexpr int col_offset = kWideCols<Part> ? kWideCol<Part> * 64 : (Part == OColumnPartition::Right ? 64 : 0);
        const OutputMma<Part> mma;
        const auto coords = mma.get_thread_slice(kFull<Part> ? threadIdx.x : threadIdx.x % 32).partition_C(
            make_identity_tensor(make_shape(Int<WarpRows>{}, Int<WarpCols>{})));
        static_assert(decltype(size<0>(shape<0>(coords)))::value == 2);
        #pragma unroll
        for (int wm = 0; wm < size<1>(coords); ++wm) {
            #pragma unroll
            for (int mm = 0; mm < size<1>(shape<0>(coords)); ++mm) {
                const int row = row_offset + get<0>(coords(make_coord(0, mm, 0), wm, 0));
                if (tile.row + row >= rows)
                    continue;
                auto* out = tile.out + int64_t(tile.row + row) * DRow + tile.col;
                const float row_scale = sa[row];
                #pragma unroll
                for (int wn = 0; wn < size<2>(coords); ++wn) {
                    if (skip_output_atom<Part>(wm, wn))
                        continue;
                    #pragma unroll
                    for (int nn = 0; nn < size<2>(shape<0>(coords)); ++nn) {
                        const int col = col_offset + get<1>(coords(make_coord(0, mm, nn), wm, wn));
                        // FP8 MMA yields adjacent pairs, and N is 16-channel aligned.
                        if (N % BN == 0 || tile.col + col < N) {
                            const float lo = acc(make_coord(0, mm, nn), wm, wn) * row_scale * sb[col];
                            const float hi = acc(make_coord(1, mm, nn), wm, wn) * row_scale * sb[col + 1];
                            reinterpret_cast<uint32_t*>(out + col)[0] = epilogue::quant::bf16_pair(lo, hi);
                        }
                    }
                }
            }
        }
        if constexpr (Part == OColumnPartition::Full)
            Config::barrier();
    }
};

} // namespace deep_gemm::v41f_projection
