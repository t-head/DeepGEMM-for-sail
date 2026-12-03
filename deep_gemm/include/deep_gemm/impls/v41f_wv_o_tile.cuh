#pragma once

#include <cstdint>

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

template <int BM, int BN, int BK, int WM, int WN, int S,
          bool Prefetch = false, bool ColumnWarpsFirst = false, bool CountedBarrier = false>
struct ProjectionTile {
    static_assert(BK == 128 && BM % WM == 0 && BN % WN == 0 && S >= 2);
    static constexpr int M = BM, N = BN, K = BK, Stages = S;
    static constexpr int WarpsM = BM / WM, WarpsN = BN / WN;
    static constexpr int ThreadNum = 32 * WarpsM * WarpsN;
    static constexpr bool PrefetchNext = Prefetch;
    static constexpr int BOffset = BM * BK * (Prefetch ? 1 : S);

    using WarpShape = cute::Shape<cute::Int<WarpsM>, cute::Int<WarpsN>, cute::_1>;
    using WarpLayout = cute::conditional_t<ColumnWarpsFirst,
        cute::Layout<WarpShape, cute::Stride<cute::Int<WarpsN>, cute::_1, cute::Int<WarpsM * WarpsN>>>,
        cute::Layout<WarpShape>>;
    using Mma = cute::TiledMMA<cute::MMA_Atom<cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
        WarpLayout, cute::Tile<cute::Int<WarpsM * 16>, cute::Int<WarpsN * 16>, cute::_32>>;
    using A = ProjectionOperand<BM, (Prefetch ? BM + BN : BM) * BK, false>;
    using B = ProjectionOperand<BN, (Prefetch ? BM + BN : BN) * BK, true>;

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
    static_assert(N % 16 == 0 && BN % 16 == 0);
    static constexpr int AStageBytes = (Config::PrefetchNext ? BM + BN : BM) * BK;
    static constexpr int BStageBytes = (Config::PrefetchNext ? BM + BN : BN) * BK;

    typename A::G2S copy_a;
    typename B::G2S copy_b;
    char* smem;
    int warp;

    template <class Atom, int Rows, int StageBytes>
    CUTLASS_DEVICE static auto shared_tile(char* base) {
        using namespace cute;
        const auto layout = typename Atom::SmemAtom{};
        return make_tensor(make_smem_ptr(reinterpret_cast<Fp8*>(base)),
            make_layout(make_shape(Int<Rows>{}, Int<BK>{}, Int<Stages>{}),
                        make_stride(stride<0>(layout), stride<1>(layout), Int<StageBytes>{})));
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
            copy_slice_a.partition_D(shared_tile<A, BM, AStageBytes>(smem)),
            copy_slice_b.partition_D(shared_tile<B, BN, BStageBytes>(smem + Config::BOffset)));
    }

    template <class Operands>
    CUTLASS_DEVICE void load(const Operands& operands, int k, int stage) {
        using namespace cute;
        copy_aiu<BM != 256 || BN != 256>(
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

    CUTLASS_DEVICE void load_scales(const Tile& tile, int rows, int stage) const {
        using CopyScale = cute::PPU_CP_ASYNC_CACHEGLOBAL<float>;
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

    template <class Operands>
    CUTLASS_DEVICE auto multiply(const Operands& operands, const Tile& tile, int rows, int stage) {
        using namespace cute;
        if constexpr (!Config::PrefetchNext)
            prefill(operands, stage);
        load(operands, Stages - 1, (stage + Stages - 1) % Stages);
        cp_async_fence();

        const auto shared_a = shared_tile<A, BM, AStageBytes>(smem);
        const auto shared_b = shared_tile<B, BN, BStageBytes>(smem + Config::BOffset);
        const typename Config::Mma mma;
        const auto thread_mma = mma.get_thread_slice(threadIdx.x);
        auto regs_a = thread_mma.partition_fragment_A(shared_a(_, _, 0));
        auto regs_b = thread_mma.partition_fragment_B(shared_b(_, _, 0));
        auto accum = partition_fragment_C(mma, make_shape(Int<BM>{}, Int<BN>{}));
        clear(accum);

        const auto copy_s2r_a = make_tiled_copy_A(typename A::S2R{}, mma);
        const auto copy_s2r_b = make_tiled_copy_B(typename B::S2R{}, mma);
        const auto slice_a = copy_s2r_a.get_thread_slice(warp * 32);
        const auto slice_b = copy_s2r_b.get_thread_slice(warp * 32);
        const auto src_a = slice_a.partition_S(make_mix_tensor_like(shared_a));
        const auto src_b = slice_b.partition_S(make_mix_tensor_like(shared_b));
        auto dst_a = slice_a.retile_D(regs_a);
        auto dst_b = slice_b.retile_D(regs_b);
        constexpr int Steps = decltype(size<2>(dst_a))::value;
        constexpr int MmasPerStep = decltype(size<2>(regs_a))::value / Steps;
        static_assert(Steps >= 2);

        cp_async_wait<Stages - 1>();
        Config::barrier();
        copy(copy_s2r_a, src_a(_, _, Int<0>{}, stage), dst_a(_, _, Int<0>{}));
        copy(copy_s2r_b, src_b(_, _, Int<0>{}, stage), dst_b(_, _, Int<0>{}));

        // Reuse the first stage released during the drain for row and channel scales.
        const int scale_stage = (stage + KTiles) % Stages;
        const auto multiply_stage = [&](int k) {
            for_each(make_int_sequence<Steps>{}, [&](auto step) {
                constexpr int NextStep = (decltype(step)::value + 1) % Steps;
                copy(copy_s2r_a, src_a(_, _, Int<NextStep>{}, stage), dst_a(_, _, Int<NextStep>{}));
                copy(copy_s2r_b, src_b(_, _, Int<NextStep>{}, stage), dst_b(_, _, Int<NextStep>{}));
                #pragma unroll
                for (int i = 0; i < MmasPerStep; ++i) {
                    const int atom = step * MmasPerStep + i;
                    gemm(mma, accum, regs_a(_, _, atom), regs_b(_, _, atom), accum);
                }
                if constexpr (decltype(step)::value == Steps - 2) {
                    cp_async_wait<Stages - 2>();
                    Config::barrier();
                    if (k + Stages < KTiles)
                        load(operands, k + Stages, stage);
                    else if (k + Stages == KTiles)
                        load_scales(tile, rows, scale_stage);
                    cp_async_fence();
                    stage = stage + 1 == Stages ? 0 : stage + 1;
                }
            });
        };
        multiply_stage(0);
        #pragma unroll 1
        for (int k = 1; k < KTiles; ++k)
            multiply_stage(k);
        return accum;
    }

    CUTLASS_DEVICE static int scale_stage(int first_stage) {
        return (first_stage + KTiles) % Stages;
    }

    template <class Accum>
    CUTLASS_DEVICE void store(const Accum& acc, const Tile& tile, int rows, int stage) const {
        using namespace cute;
        const auto sa = a_scale_stage(stage);
        const auto sb = b_scale_stage(stage);
        const typename Config::Mma mma;
        const auto coords = mma.get_thread_slice(threadIdx.x).partition_C(
            make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
        static_assert(decltype(size<0>(shape<0>(coords)))::value == 2);
        #pragma unroll
        for (int wm = 0; wm < size<1>(coords); ++wm) {
            #pragma unroll
            for (int mm = 0; mm < size<1>(shape<0>(coords)); ++mm) {
                const int row = get<0>(coords(make_coord(0, mm, 0), wm, 0));
                if (tile.row + row >= rows)
                    continue;
                auto* out = tile.out + int64_t(tile.row + row) * DRow + tile.col;
                const float row_scale = sa[row];
                #pragma unroll
                for (int wn = 0; wn < size<2>(coords); ++wn) {
                    #pragma unroll
                    for (int nn = 0; nn < size<2>(shape<0>(coords)); ++nn) {
                        const int col = get<1>(coords(make_coord(0, mm, nn), wm, wn));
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
        Config::barrier();
    }
};

} // namespace deep_gemm::v41f_projection
