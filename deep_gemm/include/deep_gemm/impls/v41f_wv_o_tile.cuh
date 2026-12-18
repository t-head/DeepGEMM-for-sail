#pragma once

#include <cstdint>
#include <deep_gemm/common/api_cooperative_groups.cuh>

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
#include <deep_gemm/tix/ld_st.cuh>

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

enum class OColumnPartition { Full, Left, Right, MainRows, WideCol0, WideCol1, WideCol2, WideCol3 };

template <int BM, int BN, int BK, int WM, int WN, int S,
          bool Prefetch = false, bool ColumnWarpsFirst = false, bool CountedBarrier = false,
          bool ExtraWeightStage = false, bool PairedWarps = false,
          bool SplitLastRows = false, int StagePadding = 0>
struct ProjectionTile {
    static constexpr int M = BM, N = BN, K = BK, Stages = S;
    static constexpr int MainM = SplitLastRows ? BM - 64 : BM;
    static constexpr bool PairedTail = SplitLastRows;
    static_assert(BK == 128 && MainM % WM == 0 && BN % WN == 0 && S >= 2);
    static constexpr int WarpsM = MainM / WM, WarpsN = BN / WN;
    static constexpr int MainThreads = 32 * WarpsM * (PairedWarps ? 2 : WarpsN);
    // Two warp pairs share the final 64 rows of a 256x144 O tile.
    static constexpr int ThreadNum = MainThreads + (PairedTail ? 4 * 32 : 0);
    static_assert(!PairedWarps || (BM == 384 && BN == 144 && WM == 48 && CountedBarrier));
    static_assert(!PairedTail || (BM == 256 && BN == 144 && WM == 48 && WN == 48 && CountedBarrier));
    static constexpr int FixedRows = 0;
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

template <int Rows, class Tile>
struct FixedProjectionTile : Tile {
    static constexpr int FixedRows = Rows;
};

template <class Config, int K, int N, int ARow, int DRow, int ScaleRowStride,
          bool SlabO = false, bool StreamWeights = false, bool PrefixWv = false,
          int PrefillAlignment = 0, bool ChainTiles = false>
class ProjectionPipeline {
    using Fp8 = ProjectionFp8;
    using Bf16 = ProjectionBf16;
    using A = typename Config::A;
    using B = typename Config::B;
    static constexpr int BM = Config::M, BN = Config::N, BK = Config::K;
    static constexpr int Stages = Config::Stages, KTiles = K / BK;
    // Keep scales alive while the O prologue writes B into the same shared memory.
    static constexpr bool TailScales = StreamWeights && K == 4096 && BM != 256;
    static constexpr int RowSlot = 248 * 1024, ChannelSlot = 250 * 1024;
    static_assert(!TailScales || ((BM + BN) * BK * Stages <= RowSlot &&
                  RowSlot + BM * sizeof(float) <= ChannelSlot && ChannelSlot + BN * sizeof(float) <= 256 * 1024));
    static_assert(K % BK == 0 && KTiles >= Stages);
    static constexpr bool FullWv256 = Config::FixedRows == 256 && K == 4096 && BM == 256;
    static constexpr bool TwoSlabs = Config::FixedRows == 512;
    // HGRTC uses the existing single-lane reduction for this shape.
#if defined(__HGGCCC_RTC__)
    static constexpr bool Register256 = false;
#else
    static constexpr bool Register256 = StreamWeights && Config::FixedRows == 256;
#endif
    static constexpr bool Pair256 = Register256 && K == 4096;
    static constexpr bool DirectWv = FullWv256 && Pair256;
    static constexpr bool Prefill = PrefillAlignment != 0;
    // Stagger the two-slab operand loads across MMA groups to avoid spilling O accumulators.
    static constexpr bool DirectSquare = DirectWv || TwoSlabs || Prefill;
    static constexpr bool SplitLoads = FullWv256 || DirectSquare;
    // The 4K Wv pipeline uses the prefill load schedule. Its O tiles share the 2K schedule.
    static constexpr bool MixedWaves = Config::FixedRows == 2048 || (Config::FixedRows == 4096 && K == 8192);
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
    CUTLASS_DEVICE static constexpr int warp_rows() {
        if constexpr (kFull<Part>)
            return Config::MainM;
        if constexpr (kWideCols<Part>)
            return 64;
        return Config::PairedTail ? 32 : 48;
    }

    template <OColumnPartition Part>
    CUTLASS_DEVICE int first_row() const {
        if constexpr (kFull<Part>)
            return 0;
        if constexpr (kWideCols<Part>)
            return (warp % 4) * warp_rows<Part>();
        if constexpr (Config::PairedTail)
            return Config::MainM + (warp % 2) * warp_rows<Part>();
        return (warp % Config::WarpsM) * warp_rows<Part>();
    }

    template <OColumnPartition Part>
    CUTLASS_DEVICE static constexpr bool skip_output_atom(int row, int col) {
        // The four 64x80 warp tiles overlap by one 16-column atom.
        // Assign the shared column by row so each warp computes 17 atoms.
        if constexpr (kWideCols<Part>) {
            constexpr int c = kWideCol<Part>;
            return (col == 0 && c != 0 && row < c) || (col == 4 && c != 3 && row > c);
        }
        // The paired tail gives the overlap to the right warp on its first
        // 16 rows and to the left warp on the second 16 rows.
        if constexpr (Config::PairedTail) {
            if constexpr (Part == OColumnPartition::Left)
                return row == 0 && col == 4;
            if constexpr (Part == OColumnPartition::Right)
                return row == 1 && col == 0;
        }
        if constexpr (Part == OColumnPartition::Left)
            return row == 2 && col == 4;
        if constexpr (Part == OColumnPartition::Right)
            return row < 2 && col == 0;
        return false;
    }

    CUTLASS_DEVICE float* a_scale_stage(int stage) const {
        if constexpr (TailScales)
            return reinterpret_cast<float*>(smem + RowSlot);
        return reinterpret_cast<float*>(smem + stage * AStageBytes);
    }

    CUTLASS_DEVICE float* b_scale_stage(int stage) const {
        if constexpr (TailScales)
            return reinterpret_cast<float*>(smem + ChannelSlot);
        return reinterpret_cast<float*>(smem + Config::BOffset + stage * BStageBytes);
    }

public:
    static constexpr bool DrainO = Register256 && K == 8192;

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

    // Keep the shared activation panels cached. Weight panels consumed only
    // once can use the streaming AIU path.
    template <class Source, class Destination>
    CUTLASS_DEVICE void stream_weight(const Source& src, Destination dst) const {
        static_assert(BK == 128 && BN % 16 == 0);
        const auto& desc = copy_b.desc_;
        const auto coord = src.data().coord_;
        const uint64_t stride = desc.stride_w;
        const int col = cute::get<0>(coord), row = cute::get<1>(coord);
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b8"
            "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
            :: "r"(cute::raw_pointer_cast(dst.data())), "l"(src.data().ptr_.get()),
               "r"(desc.dim_w), "r"(desc.dim_h), "r"(1), "r"(BK), "r"(BN), "r"(1),
               "l"(stride), "l"(stride * desc.dim_h), "r"(col), "r"(row), "r"(0), "r"(0));
    }

    template <class Operands>
    CUTLASS_DEVICE void load(const Operands& operands, int k, int stage) {
        using namespace cute;
        // The 448-row O tiles issue A and B from the same warp.
        constexpr bool split_aiu = (BM != 256 || BN != 256) && !(K == 8192 && BM == 448);
        if constexpr (StreamWeights || (SlabO && BN == 112)) {
            if (warp == 0)
                copy(copy_a, get<0>(operands)(_, _, _, k), get<2>(operands)(_, _, _, stage));
            // Separate the 112-column slab loads. Wv slabs cache a subset of K tiles.
            constexpr bool slab_wv = Config::PrefetchNext && K == 4096;
            constexpr int wv_issuer = Config::FixedRows == 256 ? 2 : (Config::ThreadNum > 128 ? 4 : 1);
            constexpr int issuer = SlabO ? 4 : K == 4096 ? wv_issuer : int(split_aiu);
            if (warp == issuer) {
                auto src = get<1>(operands)(_, _, _, k);
                auto dst = get<3>(operands)(_, _, _, stage);
                // The row stripes reuse their prefix panels.
                if (!StreamWeights || PrefixWv || (slab_wv && k % (TwoSlabs ? 16 : 8) == 0))
                    copy(copy_b, src, dst);
                else
                    stream_weight(src, dst);
            }
        } else {
            copy_aiu<split_aiu>(
                copy_a, get<0>(operands)(_, _, _, k), get<2>(operands)(_, _, _, stage),
                copy_b, get<1>(operands)(_, _, _, k), get<3>(operands)(_, _, _, stage), warp);
        }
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
        static_assert(Config::PrefetchNext || (TwoSlabs && Weight));
        constexpr int count = TwoSlabs ? 1 : Config::PrefillStages;
        #pragma unroll
        for (int k = 0; k < count; ++k) {
            if constexpr (Weight) {
                constexpr int issuer = TwoSlabs ? 4 : (Config::FixedRows == 256 ? 2 : 1);
                if (warp == issuer) {
                    if constexpr (StreamWeights || TwoSlabs)
                        stream_weight(get<1>(operands)(_, _, _, k), get<3>(operands)(_, _, _, k));
                    else
                        copy(copy_b, get<1>(operands)(_, _, _, k), get<3>(operands)(_, _, _, k));
                }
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
            // Only complete prefill tiles and Wv register slabs can skip the row check.
            if (PrefillAlignment >= BM || (StreamWeights && K == 4096 && Config::PrefetchNext) ||
                tile.row + i < rows)
                CopyScale::copy(tile.sa[int64_t(tile.row + i) * ScaleRowStride], sa[i]);
        #pragma unroll
        for (int i = threadIdx.x; i < BN; i += Config::ThreadNum)
            if (N % BN == 0 || tile.col + i < N)
                CopyScale::copy(tile.sb[tile.col + i], sb[i]);
    }

    template <OColumnPartition Part = OColumnPartition::Full, bool Slab = false, int SuffixPanels = 0, class Operands>
    CUTLASS_DEVICE auto multiply(const Operands& operands, const Tile& tile, int rows, int stage,
                                  const uint32_t* suffix_ready = nullptr, const Tile* next = nullptr) {
        using namespace cute;
        const auto load_a = [&](int k, int slot) {
            copy(copy_a, get<0>(operands)(_, _, _, k), get<2>(operands)(_, _, _, slot));
        };
        const auto load_b = [&](int k, int slot) {
            copy(copy_b, get<1>(operands)(_, _, _, k), get<3>(operands)(_, _, _, slot));
        };
        const auto load_last = [&] {
            load(operands, Stages - 1, (stage + Stages - 1) % Stages);
            cp_async_fence();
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
        } else if constexpr (TwoSlabs && K == 8192) {
            // B[0] was issued before the row-ready wait, possibly by another warp.
            cp_async_wait<0>();
            #pragma unroll
            for (int k = 0; k < Stages; ++k) {
                if (warp == 0) {
                    load_a(k, k);
                    if (k != 0)
                        load_b(k, k);
                }
                cp_async_fence();
            }
        } else {
            if constexpr (!Config::PrefetchNext)
                prefill(operands, stage);
            if constexpr (!ChainTiles)
                load_last();
        }

        constexpr int WarpRows = warp_rows<Part>();
        constexpr int WarpCols = kFull<Part> ? BN : 80;
        const int row_offset = first_row<Part>();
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

        // TSM addresses are in 16-byte units. Prefetched tiles interleave A and B
        // in 64 KiB slots. The other square tiles keep two separate rings.
        static_assert(!DirectSquare || (BM == 256 && BN == 256 && BK == 128 && !Config::ColumnsFirst &&
                                        Config::WarpsM == 4 && Config::WarpsN == 4 && AStageBytes == BStageBytes));
        static_assert(!DirectSquare || (Config::PrefetchNext
            ? Config::BOffset == 32768 && AStageBytes == 65536
            : Config::BOffset == Stages * 32768 && AStageBytes == 32768));
        const auto read_square = [&](auto side, auto step, auto dst, int slot) {
            constexpr bool left = decltype(side)::value;
            const int warp_idx = left ? (warp & 3) : (warp >> 2);
            const int base = (slot * (AStageBytes / 16)) | (warp_idx * 128);
            for_each(make_int_sequence<4>{}, [&](auto atom) {
                const int offset = (left ? 0 : Config::BOffset / 16) + atom * 512 + step * 2;
                auto* out = reinterpret_cast<int*>(raw_pointer_cast(dst(_, atom, step).data()));
                PPU0015_TSM_LD_SWZL_IMPL<Fp8, false>()(out, base + offset, left ? 1 : 64, left ? 64 : 1, 0);
            });
        };

        if constexpr (DeepWeights) {
            if (warp == 0)
                cp_async_wait<Stages - 1>();
            else if (warp == 1)
                cp_async_wait<WeightStages - 1>();
        } else {
            // A chained tile has one fewer stage in flight until K0 releases the scale slot.
            cp_async_wait<Stages - (ChainTiles ? 2 : 1)>();
        }
        Config::barrier();
        // The prefetched O tiles have room for two steps of A and B registers.
        // Issue the final shared loads before recycling their K stage.
        constexpr bool early_o = StreamWeights && K == 8192;
        constexpr bool short_wv = K == 4096 && Config::FixedRows == 32;
        constexpr bool phased_wv = Slab || short_wv;
        static_assert(!early_o || Stages == 4 || Stages == 8);
        constexpr int Lead = early_o ? 2 : 1;
        static_assert(Steps > Lead);
        // On the 144-column O tile keep B two steps ahead, but bring
        // only A0 across the stage boundary. A1 and A2 follow together.
        constexpr bool stagger_a = early_o && Config::PairedTail && Config::FixedRows == 256;
        static_assert(!stagger_a || (Steps == 4 && Lead == 2));
        // Keep the first pair of TSM loads inline for the 64-row O tile.
        if constexpr (BM == 64 && K == 8192 && !StreamWeights) {
            copy(copy_s2r_a, src_a(_, _, Int<0>{}, stage), dst_a(_, _, Int<0>{}));
            copy(copy_s2r_b, src_b(_, _, Int<0>{}, stage), dst_b(_, _, Int<0>{}));
        } else {
            for_each(make_int_sequence<Lead>{}, [&](auto offset) {
                if constexpr (DirectSquare) {
                    read_square(true_type{}, offset, dst_a, stage);
                    read_square(false_type{}, offset, dst_b, stage);
                } else {
                    if constexpr (!stagger_a || decltype(offset)::value == 0)
                        copy(copy_s2r_a, src_a(_, _, offset, stage), dst_a(_, _, offset));
                    copy(copy_s2r_b, src_b(_, _, offset, stage), dst_b(_, _, offset));
                }
            });
        }

        // The first barrier also releases the preceding tile's scale slot.
        if constexpr (ChainTiles)
            load_last();
        // Reuse the first stage released during the drain for row and channel scales.
        const int scale_stage = (stage + KTiles) % Stages;
        int b_stage = stage;
        enum class Phase { Normal, Refill, Scale, Drain, Last, Prefix };
        const auto multiply_stage = [&](int k, auto phase) {
            constexpr auto action = decltype(phase)::value;
            constexpr bool last = action == Phase::Last;
            for_each(make_int_sequence<Steps>{}, [&](auto step) {
                constexpr int NextStep = (decltype(step)::value + Lead) % Steps;
                constexpr bool load_next = !last || decltype(step)::value < Steps - Lead;
                if constexpr (load_next) {
                    // Issue B first on the split prefix and the 144-column O tiles.
                    constexpr bool b_first = Config::FixedRows == 256 && (PrefixWv || BN == 144);
                    if constexpr (!SplitLoads && !b_first)
                        copy(copy_s2r_a, src_a(_, _, Int<NextStep>{}, stage), dst_a(_, _, Int<NextStep>{}));
                    if constexpr (DirectSquare)
                        read_square(false_type{}, Int<NextStep>{}, dst_b, stage);
                    else
                        copy(copy_s2r_b, src_b(_, _, Int<NextStep>{}, DeepWeights ? b_stage : stage), dst_b(_, _, Int<NextStep>{}));
                    if constexpr (!FullWv256 && b_first) {
                        if constexpr (stagger_a && decltype(step)::value == 0)
                            copy(copy_s2r_a, src_a(_, _, Int<1>{}, stage), dst_a(_, _, Int<1>{}));
                        if constexpr (!stagger_a || decltype(step)::value != 2) {
                            constexpr int next_a = stagger_a && decltype(step)::value == 3 ? 0 : NextStep;
                            copy(copy_s2r_a, src_a(_, _, Int<next_a>{}, stage), dst_a(_, _, Int<next_a>{}));
                        }
                    }
                }
                if constexpr (MixedWaves ? K == 4096 : (early_o || (SlabO && BN == 256)))
                    __ppu_sched_bound();
                #pragma unroll
                for (int i = 0; i < MmasPerStep; ++i) {
                    const int atom = step * MmasPerStep + i;
                    // The second pass uses the opposite row order for wide O tiles.
                    constexpr bool wide_o = SlabO && BN == 144;
                    if constexpr (SplitLoads) {
                        // Keep two groups of eight MMAs to interleave operand loads.
                        static_assert(BM == 256 && BN == 256 && Config::WarpsM == 4 && Config::WarpsN == 4);
                        for_each(make_int_sequence<16>{}, [&](auto index) {
                            constexpr int pos = decltype(index)::value;
                            // Swap adjacent rows on odd K steps without reordering any accumulator's K sum.
                            constexpr int m = pos / 4 ^ (Pair256 ? decltype(step)::value % 2 : 0);
                            constexpr int n = Pair256 ? (pos % 4 + 4 - m) % 4 : (m % 2 ? 3 - pos % 4 : pos % 4);
                            if constexpr (pos == 8) {
                                // Load B before the first eight MMAs and A before the next eight.
                                if constexpr (load_next) {
                                    static_assert(MmasPerStep == 1);
                                    if constexpr (DirectSquare)
                                        read_square(true_type{}, Int<NextStep>{}, dst_a, stage);
                                    else
                                        copy(copy_s2r_a, src_a(_, _, Int<NextStep>{}, stage), dst_a(_, _, Int<NextStep>{}));
                                }
                                __ppu_sched_bound();
                            }
                            gemm(mma, accum(_, m, n), regs_a(_, m, atom), regs_b(_, n, atom), accum(_, m, n));
                        });
                    } else if constexpr (kFull<Part> && !wide_o) {
                        gemm(mma, accum, regs_a(_, _, atom), regs_b(_, _, atom), accum);
                    } else {
                        const auto a = regs_a(_, _, atom);
                        const auto b = regs_b(_, _, atom);
                        constexpr int RowAtoms = decltype(size<1>(a))::value;
                        constexpr int ColAtoms = decltype(size<1>(b))::value;
                        for_each(make_int_sequence<ColAtoms>{}, [&](auto col) {
                            constexpr int c = decltype(col)::value;
                            for_each(make_int_sequence<RowAtoms>{}, [&](auto row) {
                                constexpr int i = decltype(row)::value;
                                // Stagger the two rows of the paired 32x80 tail by one column atom.
                                constexpr int n = Config::PairedTail ? (c + i) % ColAtoms : c;
                                constexpr bool reverse = wide_o ? c % 2 == 0 : !Config::PairedTail && c % 2;
                                constexpr int m = reverse ? RowAtoms - 1 - i : i;
                                if constexpr (!skip_output_atom<Part>(m, n))
                                    gemm(mma, accum(_, m, n), a(_, m), b(_, n), accum(_, m, n));
                            });
                        });
                    }
                }
                // On the last tile, retire scale copies while the final K32
                // still has independent MMAs. All TSM operand reads have issued.
                if constexpr (last && (DirectWv || DrainO) && decltype(step)::value == Steps - 2) {
                    if constexpr (DirectWv) {
                        cp_async_wait<0>();
                    } else {
                        // The O loop committed every copy before the last tile.
                        asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
                    }
                    Config::barrier();
                }
                if constexpr (decltype(step)::value == Steps - 1 - Lead) {
                    if constexpr (!last) {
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
                            // Only synchronize the warps that reuse this stage.
                            if constexpr (Slab)
                                __ppu_barrier_sync(6, Config::ThreadNum);
                            else if constexpr (MixedWaves || TwoSlabs || (early_o && Config::PairedTail))
                                __ppu_barrier_sync(4, Config::ThreadNum, 0u);
                            else
                                Config::barrier();
                            // The first A refill can read beyond the published prefix.
                            if constexpr (action == Phase::Prefix) {
                                if (threadIdx.x == 0)
                                    while (tix::ld_acq(suffix_ready) < SuffixPanels) {}
                                if (threadIdx.x < 32)
                                    __syncwarp();
                            }
                            if (phased_wv ? action == Phase::Refill : k + Stages < KTiles)
                                load(operands, k + Stages, stage);
                            else if (phased_wv ? action == Phase::Scale : k + Stages == KTiles)
                                load_scales(tile, rows, scale_stage);
                            else if constexpr (ChainTiles)
                                load(this->operands(*next, rows), k + Stages - KTiles - 1, stage);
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
                multiply_stage(k, C<Phase::Normal>{});
            multiply_stage(KTiles - 1, C<Phase::Last>{});
        } else if constexpr (ChainTiles || phased_wv) {
            // Keep scale loading and drain work outside the steady-state K loop.
            static_assert(ChainTiles ? (Prefill && Config::PrefetchNext && Stages == 4)
                                     : (KTiles == 32 && BN == 256 && (short_wv || (Stages == 4 && BM == 256))));
            multiply_stage(0, C<Phase::Refill>{});
            #pragma unroll 1
            for (int k = 1; k < KTiles - Stages; ++k)
                multiply_stage(k, C<Phase::Refill>{});
            multiply_stage(KTiles - Stages, C<Phase::Scale>{});
            if constexpr (ChainTiles) {
                #pragma unroll 3
                for (int k = KTiles - Stages + 1; k < KTiles; ++k)
                    multiply_stage(k, C<Phase::Drain>{});
            } else {
                #pragma unroll 1
                for (int k = KTiles - Stages + 1; k < KTiles - 1; ++k)
                    multiply_stage(k, C<Phase::Drain>{});
                multiply_stage(KTiles - 1, C<Phase::Last>{});
            }
        } else {
            // Skip the next operand loads on the final K tile.
            constexpr bool separate_last = early_o || Pair256 || TwoSlabs || Config::FixedRows == 1024 ||
                                           (MixedWaves && K == 4096);
            multiply_stage(0, C<early_o ? Phase::Prefix : Phase::Normal>{});
            #pragma unroll 1
            for (int k = 1; k < KTiles - int(separate_last); ++k)
                multiply_stage(k, C<Phase::Normal>{});
            if constexpr (separate_last)
                multiply_stage(KTiles - 1, C<Phase::Last>{});
        }
        return accum;
    }

    CUTLASS_DEVICE static constexpr int scale_stage(int first_stage) {
        return (first_stage + KTiles) % Stages;
    }

    template <class O>
    CUTLASS_DEVICE static constexpr bool can_prefetch_o() {
        constexpr int Capacity = 256 * 1024;
        constexpr int RowBegin = TailScales ? RowSlot : scale_stage(0) * AStageBytes;
        constexpr int ChannelBegin = TailScales ? ChannelSlot : Config::BOffset + scale_stage(0) * BStageBytes;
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

    // Reduce the maxima of rows r and r + 8 in parallel across column warps.
    CUTLASS_DEVICE static uint32_t packed_warp_max(const float* maxima, int pair) {
        uint32_t bits = 0;
        #pragma unroll
        for (int w = 0; w < Config::WarpsN; ++w)
            bits = __vmaxu2(bits, __float_as_uint(maxima[w * (BM / 2) + pair]));
        return bits;
    }

    // One word holds two nonnegative row maxima, eight rows apart on the
    // two-slab path and 128 apart otherwise. The ready bit and maxima
    // travel in the same relaxed GPU-scope access. Every slab owns distinct words.
    CUTLASS_DEVICE void exchange_row_maxima(const float* maxima, float* inverse, float* scales,
                                           uint32_t* words, int producer) const {
        static_assert(BM == 256 && BN == 256 && Config::ThreadNum == 512);
        constexpr uint32_t ready = 0x80000000u;
        constexpr int stripe = 8;
        const int tid = threadIdx.x;
        const auto index = [](int row, int col) {
            return (row / stripe * 32 + col) * stripe + row % stripe;
        };
        if (tid < BM / 2) {
            uint32_t packed = 0;
            if constexpr (TwoSlabs) {
                packed = packed_warp_max(maxima, tid) | ready;
            } else {
                float partial[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int row = tid + i * (BM / 2);
                    float top = maxima[row];
                    #pragma unroll
                    for (int w = 1; w < Config::WarpsN; ++w)
                        top = fmaxf(top, maxima[w * BM + row]);
                    partial[i] = top;
                }
                packed = epilogue::quant::bf16_pair(partial[0], partial[1]) | ready;
            }
            asm volatile("ppu.st.relaxed.gpu.b32 [%0], %1;" ::
                         "l"(words + index(tid, producer)), "r"(packed) : "memory");
        }
        // Each resident CTA publishes all of its words before its warps poll.
        // Four lanes per pair then read eight peers each, covering all 32 CTAs.
        Config::barrier();
        const int lane = tid % 4;
        const int pair = tid / 4;
        uint32_t peers[8];
        for (;;) {
            uint32_t complete = ready;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const auto* src = words + index(pair, lane + 4 * j);
                asm volatile("ppu.ld.relaxed.gpu.b32 %0, [%1];" : "=r"(peers[j]) : "l"(src) : "memory");
                complete &= peers[j];
            }
            if (complete)
                break;
        }
        // Every high half now has the same ready bit. Unsigned max preserves
        // the order, so strip the bit just once when decoding the result.
        uint32_t both = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            both = __vmaxu2(both, peers[j]);
        both = __vmaxu2(both, __shfl_xor_sync(0xffffffffu, both, 2, 4));
        both = __vmaxu2(both, __shfl_xor_sync(0xffffffffu, both, 1, 4));
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = TwoSlabs ? (pair / 8) * 16 + pair % 8 + i * 8 : pair + i * (BM / 2);
                const float top = fmaxf(__uint_as_float(((both >> (16 * i)) & 0x7fffu) << 16), 1e-10f);
                if (producer == 0)
                    scales[row] = top * (1.0f / 448.0f);
                inverse[row] = __fdividef(448.0f, top);
            }
        }
    }

    template <int RowTiles, bool FullRows, class Prefetch>
    CUTLASS_DEVICE void register_row_quant(const Tile& tile, int rows, bool active, int producer, Fp8* fp8,
                                         float* scales, uint16_t* partial_max, Prefetch prefetch, int stage = 0) {
        using namespace cute;
        static_assert(RowTiles == 16 || RowTiles == 32);
        static_assert(!Config::PrefetchNext || (FullRows && KTiles % Stages == 0));
        static_assert(BM % 8 == 0 && BM <= Config::ThreadNum);
        const int tid = threadIdx.x;
        const auto partial_offset = [](int row, int col) { return row * RowTiles + col; };
        const typename Config::Mma mma;
        const auto coords = mma.get_thread_slice(tid).partition_C(
            make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
        static_assert(decltype(size<0>(shape<0>(coords)))::value == 2);
        constexpr int outer_m = decltype(size<1>(coords))::value;
        constexpr int inner_m = decltype(size<1>(shape<0>(coords)))::value;
        constexpr int outer_n = decltype(size<2>(coords))::value;
        constexpr int inner_n = decltype(size<2>(shape<0>(coords)))::value;
        uint32_t pairs[outer_m][inner_m][outer_n][inner_n];
        auto* shared = Config::PrefetchNext ? a_scale_stage(stage) : reinterpret_cast<float*>(smem);
        static_assert((1 + Config::WarpsN) * BM * sizeof(float) <= AStageBytes);
        // Short Wv tiles without O prefetch reuse the row scale slots for maxima.
        constexpr bool PackedMax = !StreamWeights && (BM == 64 || BM == 128);
        auto* maxima = PackedMax ? shared : shared + BM;
        if (active) {
            const auto operands_ = operands(tile, rows);
            const auto accum = multiply<OColumnPartition::Full, Config::PrefetchNext>(operands_, tile, rows, stage);
            if constexpr (!DirectWv) {
                cp_async_wait<0>();
                Config::barrier();
            }
            prefetch();
            const auto* sa = a_scale_stage(scale_stage(stage));
            const auto* sb = b_scale_stage(scale_stage(stage));
            // Reuse each channel scale across all rows of the fragment.
            float2 channels[outer_n][inner_n];
            if constexpr (!PackedMax) {
                #pragma unroll
                for (int wn = 0; wn < outer_n; ++wn) {
                    #pragma unroll
                    for (int nn = 0; nn < inner_n; ++nn) {
                        const int col = get<1>(coords(make_coord(0, 0, nn), 0, wn));
                        channels[wn][nn] = make_float2(sb[col], sb[col + 1]);
                    }
                }
                if constexpr (!TwoSlabs && !Pair256)
                    __ppu_sched_bound();
            }
            float lane_max[outer_m][inner_m];
            uint32_t packed_max[outer_m];
            #pragma unroll
            for (int wm = 0; wm < outer_m; ++wm) {
                #pragma unroll
                for (int mm = 0; mm < inner_m; ++mm) {
                    const int row = get<0>(coords(make_coord(0, mm, 0), wm, 0));
                    // Use the same rounded BF16 pairs for amax and FP8 conversion.
                    static_assert(inner_n == 2);
                    __ppu_bfloat162 peaks[2];
                    uint32_t peak = 0;
                    const float row_scale = FullRows || tile.row + row < rows ? sa[row] : 0.0f;
                    #pragma unroll
                    for (int wn = 0; wn < outer_n; ++wn) {
                        #pragma unroll
                        for (int nn = 0; nn < inner_n; ++nn) {
                            const auto p0 = make_coord(0, mm, nn);
                            const auto p1 = make_coord(1, mm, nn);
                            const int col = get<1>(coords(p0, wm, wn));
                            const float lo = accum(p0, wm, wn) * row_scale * (PackedMax ? sb[col] : channels[wn][nn].x);
                            const float hi = accum(p1, wm, wn) * row_scale * (PackedMax ? sb[col + 1] : channels[wn][nn].y);
                            const uint32_t bits = epilogue::quant::bf16_pair(lo, hi);
                            pairs[wm][mm][wn][nn] = bits;
                            if constexpr (PackedMax) {
                                peak = __vmaxu2(peak, bits & 0x7fff7fffu);
                            } else {
                                const auto value = __habs2(*reinterpret_cast<const __ppu_bfloat162*>(&bits));
                                peaks[nn] = wn == 0 ? value : __hmax2(peaks[nn], value);
                            }
                        }
                    }
                    float top;
                    if constexpr (PackedMax) {
                        const uint32_t bits = max(peak & 0xffffu, peak >> 16);
                        top = __uint_as_float(bits << 16);
                        // Recover the numeric maximum if a packed lane contains NaN.
                        if (bits > 0x7f80u) {
                            top = 0;
                            #pragma unroll
                            for (int wn = 0; wn < outer_n; ++wn) {
                                #pragma unroll
                                for (int nn = 0; nn < inner_n; ++nn) {
                                    const uint32_t pair = pairs[wm][mm][wn][nn];
                                    top = fmaxf(top, fabsf(__uint_as_float(pair << 16)));
                                    top = fmaxf(top, fabsf(__uint_as_float(pair & 0xffff0000u)));
                                }
                            }
                        }
                    } else {
                        const auto v = __hmax2(peaks[0], peaks[1]);
                        top = static_cast<float>(__hmax(v.x, v.y));
                    }
                    if constexpr (Config::PrefetchNext || Pair256)
                        lane_max[wm][mm] = top;
                    else
                        lane_max[wm][mm] = epilogue::quant::warp_amax<4>(top);
                }
                if constexpr (Config::PrefetchNext || Pair256) {
                    // Reduce the BF16 magnitudes of both rows in each shuffle.
                    static_assert(inner_m == 2);
                    uint32_t bits = (__float_as_uint(lane_max[wm][0]) >> 16) | __float_as_uint(lane_max[wm][1]);
                    bits = __vmaxu2(bits, __shfl_xor_sync(0xffffffffu, bits, 2, 4));
                    bits = __vmaxu2(bits, __shfl_xor_sync(0xffffffffu, bits, 1, 4));
                    if constexpr (TwoSlabs || Pair256) {
                        packed_max[wm] = bits;
                    } else {
                        lane_max[wm][0] = __uint_as_float(bits << 16);
                        lane_max[wm][1] = __uint_as_float(bits & 0xffff0000u);
                    }
                }
            }
            if constexpr (PackedMax)
                Config::barrier();
            const int warp_n = Config::ColumnsFirst ? warp % Config::WarpsN : warp / Config::WarpsM;
            if (tid % 4 == 0) {
                #pragma unroll
                for (int wm = 0; wm < outer_m; ++wm) {
                    if constexpr (TwoSlabs || Pair256) {
                        // A lane owns rows r and r + 8 in each 16-row MMA tile.
                        const int row = get<0>(coords(make_coord(0, 0, 0), wm, 0));
                        const int pair = (row / 16) * 8 + row % 8;
                        maxima[warp_n * (BM / 2) + pair] = __uint_as_float(packed_max[wm]);
                    } else {
                        #pragma unroll
                        for (int mm = 0; mm < inner_m; ++mm) {
                            const int row = get<0>(coords(make_coord(0, mm, 0), wm, 0));
                            maxima[warp_n * BM + row] = lane_max[wm][mm];
                        }
                    }
                }
            }
            Config::barrier();
            if constexpr (Config::PrefetchNext) {
                static_assert(RowTiles == 32 && FullRows);
                exchange_row_maxima(maxima, shared, scales + tile.row,
                                    reinterpret_cast<uint32_t*>(partial_max + tile.row * RowTiles), producer);
            } else if constexpr (Pair256) {
                // Both the 64-row prefix and the 256-row producers write
                // one word for rows r and r + 8 of each 16-row MMA tile.
                static_assert(FullRows && RowTiles == 32 && (BM == 64 || BM == 256));
                if (tid < BM / 2) {
                    const uint32_t bits = packed_warp_max(maxima, tid);
                    auto* packed = reinterpret_cast<uint32_t*>(partial_max);
                    packed[(tile.row / 2 + tid) * RowTiles + producer] = bits;
                }
            } else if (tid < BM && (FullRows || tile.row + tid < rows)) {
                float top = maxima[tid];
                #pragma unroll
                for (int wn = 1; wn < Config::WarpsN; ++wn)
                    top = fmaxf(top, maxima[wn * BM + tid]);
                partial_max[partial_offset(tile.row + tid, producer)] =
                    (PackedMax ? __float_as_uint(top) : epilogue::quant::bf16_pair(top, top)) >> 16;
            }
        } else {
            prefetch();
            if constexpr (Config::PrefetchNext)
                return;
        }
        if constexpr (!Config::PrefetchNext) {
            sail::cooperative_groups::this_grid().sync();
            if (!active)
                return;
        }
        if constexpr (Pair256) {
            // Four lanes share a row pair on the full-height tile. The
            // shorter prefix has enough threads for eight lanes per pair.
            constexpr int Lanes = BM == 256 ? 4 : 8;
            if (tid < BM / 2 * Lanes) {
                const int pair = tid / Lanes;
                const int lane = tid % Lanes;
                const auto* src = reinterpret_cast<const uint4*>(partial_max);
                uint32_t both = 0;
                #pragma unroll
                for (int j = 0; j < RowTiles / 4; j += Lanes) {
                    const uint4 v = src[(tile.row / 2 + pair) * (RowTiles / 4) + lane + j];
                    both = __vmaxu2(both, __vmaxu2(__vmaxu2(v.x, v.y), __vmaxu2(v.z, v.w)));
                }
                #pragma unroll
                for (int d = Lanes / 2; d > 0; d /= 2)
                    both = __vmaxu2(both, __shfl_xor_sync(0xffffffffu, both, d, Lanes));
                if (lane == 0) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int row = (pair / 8) * 16 + pair % 8 + i * 8;
                        const uint32_t bits = (both >> (16 * i)) & 0xffffu;
                        const float top = fmaxf(__uint_as_float(bits << 16), 1e-10f);
                        if (producer == 0)
                            scales[tile.row + row] = top * (1.0f / 448.0f);
                        shared[row] = __fdividef(448.0f, top);
                    }
                }
            }
        } else if constexpr (!Config::PrefetchNext) {
#if defined(__HGGCCC_RTC__)
            // With HGRTC 2.2 the subgroup reduction can miss a producer's
            // maximum. Assign the full set of packed maxima to one lane.
            constexpr int Lanes = 1;
#else
            // On full 256-row tiles, 512 threads reduce all rows in one pass.
            constexpr int Lanes = FullRows && BM == 256 ? 2 : 4;
#endif
            const int lane = tid % Lanes;
            #pragma unroll
            for (int row = tid / Lanes; row < BM; row += Config::ThreadNum / Lanes) {
                const int token = tile.row + row;
                uint32_t pair_max = 0;
                if (FullRows || token < rows) {
                    if constexpr (Lanes < 4) {
                        static_assert(RowTiles % (8 * Lanes) == 0);
                        #pragma unroll
                        for (int col = 0; col < RowTiles; col += 8 * Lanes) {
                            const auto offset = partial_offset(token, col + lane * 8);
                            const uint4 v = *reinterpret_cast<const uint4*>(partial_max + offset);
                            pair_max = __vmaxu2(pair_max, __vmaxu2(__vmaxu2(v.x, v.y), __vmaxu2(v.z, v.w)));
                        }
                    } else if constexpr (RowTiles == 32) {
                        const uint4 v = *reinterpret_cast<const uint4*>(partial_max + partial_offset(token, lane * 8));
                        pair_max = __vmaxu2(__vmaxu2(v.x, v.y), __vmaxu2(v.z, v.w));
                    } else {
                        const uint2 v = reinterpret_cast<const uint2*>(partial_max + token * RowTiles)[lane];
                        pair_max = __vmaxu2(v.x, v.y);
                    }
                }
                uint32_t top = max(pair_max & 0xffffu, pair_max >> 16);
                if constexpr (Lanes > 1)
                    top = max(top, __shfl_xor_sync(0xffffffffu, top, 1, Lanes));
                if constexpr (Lanes == 4)
                    top = max(top, __shfl_xor_sync(0xffffffffu, top, 2, Lanes));
                if (lane == 0 && (FullRows || token < rows)) {
                    const float amax = fmaxf(__uint_as_float(top << 16), 1e-10f);
                    if (producer == 0)
                        scales[token] = amax * (1.0f / 448.0f);
                    shared[row] = __fdividef(448.0f, amax);
                }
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
                        // The slab base includes tile.row. The remaining offset is
                        // bounded by the 256-row tile, independent of batch size.
                        using Offset = cute::conditional_t<Config::PrefetchNext, int, int64_t>;
                        static_assert(!Config::PrefetchNext || int64_t(BM) * DRow <= 0x7fffffff);
                        auto* dst = reinterpret_cast<uint16_t*>(out + Offset(output_row) * DRow + col);
                        if constexpr (PackedMax)
                            *dst = value;
                        else
                            asm volatile("ppu.st.global.cs.b16 [%0], %1;" :: "l"(dst), "c"(value) : "memory");
                    }
                }
            }
        }
    }

    template <OColumnPartition Part = OColumnPartition::Full, bool FullRows = false, class Accum>
    CUTLASS_DEVICE void store(const Accum& acc, const Tile& tile, int rows, int stage) const {
        using namespace cute;
        const auto sa = a_scale_stage(stage);
        const auto sb = b_scale_stage(stage);
        constexpr int WarpRows = warp_rows<Part>();
        constexpr int WarpCols = kFull<Part> ? BN : 80;
        const int row_offset = first_row<Part>();
        constexpr int col_offset = kWideCols<Part> ? kWideCol<Part> * 64 : (Part == OColumnPartition::Right ? 64 : 0);
        const OutputMma<Part> mma;
        const auto coords = mma.get_thread_slice(kFull<Part> ? threadIdx.x : threadIdx.x % 32).partition_C(
            make_identity_tensor(make_shape(Int<WarpRows>{}, Int<WarpCols>{})));
        static_assert(decltype(size<0>(shape<0>(coords)))::value == 2);

        // Each lane of a 64x64 warp tile uses eight row scales and eight
        // channel pairs. Fetch each once before writing the 64 output pairs.
        float row_scales[4][2];
        float2 col_scales[4][2];
        if constexpr (ChainTiles) {
            static_assert(Part == OColumnPartition::Full && BM == 256 && BN == 256 &&
                          Config::WarpsM == 4 && Config::WarpsN == 4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int row = get<0>(coords(make_coord(0, j, 0), i, 0));
                    row_scales[i][j] = FullRows || tile.row + row < rows ? sa[row] : 0.0f;
                    const int col = get<1>(coords(make_coord(0, 0, j), 0, i));
                    col_scales[i][j] = make_float2(sb[col], sb[col + 1]);
                }
            }
            __ppu_sched_bound();
        }
        #pragma unroll
        for (int wm = 0; wm < size<1>(coords); ++wm) {
            #pragma unroll
            for (int mm = 0; mm < size<1>(shape<0>(coords)); ++mm) {
                const int row = row_offset + get<0>(coords(make_coord(0, mm, 0), wm, 0));
                if (!SlabO && !FullRows && tile.row + row >= rows)
                    continue;
                auto* out = tile.out + int64_t(tile.row + row) * DRow + tile.col;
                const float row_scale = ChainTiles ? row_scales[wm][mm] : sa[row];
                #pragma unroll
                for (int wn = 0; wn < size<2>(coords); ++wn) {
                    if (skip_output_atom<Part>(wm, wn))
                        continue;
                    #pragma unroll
                    for (int nn = 0; nn < size<2>(shape<0>(coords)); ++nn) {
                        const int col = col_offset + get<1>(coords(make_coord(0, mm, nn), wm, wn));
                        // FP8 MMA yields adjacent pairs, and N is 16-channel aligned.
                        if (N % BN == 0 || tile.col + col < N) {
                            const float lo = acc(make_coord(0, mm, nn), wm, wn) * row_scale *
                                             (ChainTiles ? col_scales[wn][nn].x : sb[col]);
                            const float hi = acc(make_coord(1, mm, nn), wm, wn) * row_scale *
                                             (ChainTiles ? col_scales[wn][nn].y : sb[col + 1]);
                            reinterpret_cast<uint32_t*>(out + col)[0] = epilogue::quant::bf16_pair(lo, hi);
                        }
                    }
                }
            }
        }
        // Chained tiles synchronize at the next K0 load or drain on exit.
        // The prefetched decode O projection returns after this store.
        if constexpr (Part == OColumnPartition::Full && !DrainO && !ChainTiles)
            Config::barrier();
    }
};

} // namespace deep_gemm::v41f_projection
