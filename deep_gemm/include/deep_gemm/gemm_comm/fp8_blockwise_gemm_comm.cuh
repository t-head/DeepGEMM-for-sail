#pragma once
/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * Copyright (c) 2023 - 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/gemm_comm/reduce_scatter.cuh>
#include <deep_gemm/impls/fp8_gemm.cuh>
#include <cutlass/gemm/collective/ppu_mma_aiu_multistage_with_scale.hpp>
#include <cute/numeric/numeric_types.hpp>
#include <deep_gemm/gemm_comm/all_gather.cuh>
#include <cutlass/cutlass.h>
#include <cute/algorithm/functional.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/tensor_predicate.hpp>
#include <cute/numeric/arithmetic_tuple.hpp>
#include <cutlass/gemm/collective/collective_mma_decl.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/detail/blockwise_scale_layout.hpp>
#include <cutlass/gemm/collective/ppu_promotion_with_scale_accumulation.hpp>
#include <type_traits>
#include <deep_gemm/common/types.cuh>
#include <hggc_fp8.h>
#include <cutlass/workspace.h>
#include <cutlass/fast_math.h>
#include <cutlass/kernel_hardware_info.hpp>
#include <cutlass/epilogue/collective/detail.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/pipeline/pipeline.hpp>
#include <cute/tensor.hpp>
#include <cutlass/trace.h>
#include <cute/ppu_util.hpp>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cutlass/epilogue/fusion/ppu_callbacks.hpp>
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>
#include <deep_gemm/common/utils_cutlass3.cuh>
#include <deep_gemm/tix/utils.cuh>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

// Blockwise mainloop adaptations shared by ReduceScatter and AllGather.

namespace deep_gemm::fp8_ag {
namespace detail {

template <class NativeCopy, int K, int Padding, int PanelRows> struct PacketScaleCopy {
    using Tiler_MN = typename NativeCopy::Tiler_MN;
    using Layout = PacketScaleStripes<K, Padding, PanelRows>;

    struct Descriptor {
        int rows;

        template <class Element, bool Trans, int TileM, int TileK, class Stride>
        CUTLASS_DEVICE void init(void *, int m, int, Stride const &) {
            rows = m;
        }
    } desc_;
    const float *scales;
    int first_row;

    struct Slice {
        template <class Engine, class Layout>
        CUTLASS_DEVICE auto partition_S(cute::Tensor<Engine, Layout> const &tensor) const {
            // The native pipeline selects a K tile from this counting tensor.
            return cute::make_counting_tensor(cute::make_layout(
                cute::make_shape(cute::_1{}, cute::_1{}, cute::_1{}, cute::size<2>(tensor)),
                cute::make_stride(cute::_0{}, cute::_0{}, cute::_0{}, cute::_1{})));
        }

        template <class Engine, class Layout>
        CUTLASS_DEVICE auto partition_D(cute::Tensor<Engine, Layout> const &tensor) const {
            return cute::make_tensor(tensor.data(), cute::make_layout(
                cute::prepend(cute::shape(tensor), cute::_1{}), cute::prepend(cute::stride(tensor), cute::_0{})));
        }
    };

    CUTLASS_DEVICE Slice get_slice(int) const { return {}; }
};

template <class NativeCopy, int K, int Padding, int PanelRows, class SrcEngine, class SrcLayout, class DstEngine,
          class DstLayout>
CUTLASS_DEVICE void copy(PacketScaleCopy<NativeCopy, K, Padding, PanelRows> const &operand,
                         cute::Tensor<SrcEngine, SrcLayout> const &src, cute::Tensor<DstEngine, DstLayout> &dst) {
    using Layout = typename PacketScaleCopy<NativeCopy, K, Padding, PanelRows>::Layout;
    constexpr int Rows = cute::size<1>(DstLayout{}), Groups = cute::size<2>(DstLayout{});
    constexpr int Vector = sizeof(uint4) / sizeof(float);
    CUTE_STATIC_ASSERT_V(cute::stride<1>(dst) == cute::_1{});
    static_assert(Rows % Layout::Rows == 0);
    const int k_group = src(0, 0, 0) * Groups;
    const int lane = threadIdx.x % 32;
    CUTLASS_PRAGMA_UNROLL
    for (int index = lane * Vector; index < Rows * Groups; index += 32 * Vector) {
        const int row = index % Rows, group = index / Rows;
        const int global_row = operand.first_row + row;
        const bool valid = global_row < operand.desc_.rows;
        const int offset = valid ? Layout::offset(row, k_group + group) : 0;
        const auto *packed = reinterpret_cast<const uint4 *>(operand.scales + offset);
        auto *shared = reinterpret_cast<uint4 *>(&dst(0, row, group));
        cute::PPU_CP_ASYNC_CACHEALWAYS_ZFILL<uint4>::copy(*packed, *shared, valid);
    }
}

template <class Native, int K, int Padding, int PanelRows> struct RebindPacketScaleCopy;

template <class Arch, class Policy, class Tile, class A, class StrideA, class B, class StrideB, class Mma, class CopyA,
          class SmemA, class SmemCopyA, class TransformA, class CopyB, class SmemB, class SmemCopyB, class TransformB,
          int K, int Padding, int PanelRows>
struct RebindPacketScaleCopy<
    cutlass::gemm::collective::CollectiveMma<Arch, Policy, Tile, A, StrideA, B, StrideB, Mma, CopyA, SmemA, SmemCopyA,
                                             TransformA, CopyB, SmemB, SmemCopyB, TransformB>,
    K, Padding, PanelRows> {
    using Copy = cute::tuple<cute::tuple_element_t<0, CopyA>,
                             PacketScaleCopy<cute::tuple_element_t<1, CopyA>, K, Padding, PanelRows>>;
    using Type = cutlass::gemm::collective::CollectiveMma<Arch, Policy, Tile, A, StrideA, B, StrideB, Mma,
        Copy, SmemA, SmemCopyA, TransformA, CopyB, SmemB, SmemCopyB, TransformB>;
};

} // namespace detail

template <class Native, int K, int Padding, int PanelRows = 0>
struct PacketScaleMainloop : detail::RebindPacketScaleCopy<Native, K, Padding, PanelRows>::Type {
    using Base = typename detail::RebindPacketScaleCopy<Native, K, Padding, PanelRows>::Type;
    static_assert(Base::ScaleGranularityM == 1 && Base::ScaleGranularityK == 128 && Base::blockK % 128 == 0);
    static_assert(Base::ScaleMsPerTile % PacketScaleStripes<K, Padding, PanelRows>::Rows == 0 &&
                  Base::NumThreadsPerCTA >= 128);
    static_assert(sizeof(typename Base::Params) == sizeof(typename Native::Params));
    static_assert(sizeof(typename Base::SharedStorage) == sizeof(typename Native::SharedStorage));

    template <class ProblemShape, class BlockCoord>
    CUTLASS_DEVICE auto load_init(ProblemShape const &shape, BlockCoord const &coord,
                                  typename Base::Params const &params) {
        using Layout = PacketScaleStripes<K, Padding, PanelRows>;
        const int first_row = int(cute::get<0>(coord)) * Base::ScaleMsPerTile;
        // Every GEMM tile begins at a complete scale panel. Advance the
        // scale base once so the K loop only computes offsets within the tile.
        this->gmem_tiled_copy_SFA.scales = params.ptr_scale_A + Layout::offset(first_row, 0);
        this->gmem_tiled_copy_SFA.first_row = first_row;
        return Base::load_init(shape, coord, params);
    }
};

} // namespace deep_gemm::fp8_ag

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass::gemm::collective {

/////////////////////////////////////////////////////////////////////////////////////////////////

template <class AG, class BlockSync, typename Arch, int Stages_, class TileShape_, class ElementA_, class StridePairA_,
          class ElementB_, class StridePairB_, class TiledMma_, class GmemTiledCopyPairA_, class SmemLayoutAtomPairA_,
          class SmemCopyAtomA_, class TransformA_, class GmemTiledCopyPairB_, class SmemLayoutAtomPairB_,
          class SmemCopyAtomB_, class TransformB_>
struct Fp8SlabMma {
    //
    // Type Aliases
    //
    using DispatchPolicy = MainloopWithScalePPUAiu<Stages_, KernelAiuMultistageWithBlockWiseScale>;
    using TileShape = TileShape_;
    using ElementA = ElementA_;
    using StrideA = cute::tuple_element_t<0, StridePairA_>;
    using ElementB = ElementB_;
    using StrideB = cute::tuple_element_t<0, StridePairB_>;
    using TiledMma = TiledMma_;
    using ElementAccumulator = typename TiledMma::ValTypeC;

    using GmemTiledCopyA = cute::tuple_element_t<0, GmemTiledCopyPairA_>;
    using GmemTiledCopyB = cute::tuple_element_t<0, GmemTiledCopyPairB_>;
    using SmemLayoutAtomA = cute::tuple_element_t<0, SmemLayoutAtomPairA_>;
    using SmemLayoutAtomB = cute::tuple_element_t<0, SmemLayoutAtomPairB_>;
    using SmemCopyAtomA = SmemCopyAtomA_;
    using SmemCopyAtomB = SmemCopyAtomB_;

    using TransformA = TransformA_;
    using TransformB = TransformB_;
    using ElementScale = float;
    using ArchTag = Arch;

    static constexpr int NumThreadsPerCTA = size(TiledMma{});
    static constexpr bool SeparateWeightProducer = false;

    // WarpInterleaving is enabled only when NumThreadsPerCTA is 512, which satisfy the condition that 2 warp group
    // partitioned onto separate WEs.
    static constexpr bool WarpInterleaving = (NumThreadsPerCTA == 512);

    using LayoutSFA = cute::tuple_element_t<1, StridePairA_>;
    using LayoutSFB = cute::tuple_element_t<1, StridePairB_>;

    static constexpr int ScaleGranularityM = size<0, 0>(LayoutSFA{});
    static constexpr int ScaleGranularityN = size<0, 0>(LayoutSFB{});
    static constexpr int ScaleGranularityK = size<1, 0>(LayoutSFA{});
    static constexpr int blockK = size<2>(TileShape{});

    // Each tile owns complete scale-K groups; cross-tile scale accumulation is unsupported.
    static_assert(blockK >= ScaleGranularityK && blockK % ScaleGranularityK == 0,
                  "Blockwise AIU mainloop requires blockK to be a positive multiple of ScaleGranularityK.");
    static_assert(ScaleGranularityK % size<2>(typename TiledMma::AtomShape_MNK{}) == 0);

    static constexpr int ScalePromotionInterval = ScaleGranularityK / size<2>(typename TiledMma::AtomShape_MNK{});
    static_assert(ScalePromotionInterval % 4 == 0, "ScalePromotionInterval must be a multiple of 4.");
    static constexpr int ScaleMsPerTile = cute::ceil_div(size<0>(TileShape{}), Int<ScaleGranularityM>{});
    static constexpr int ScaleNsPerTile = cute::ceil_div(size<1>(TileShape{}), Int<ScaleGranularityN>{});
    static constexpr int ScaleKsPerTile = cute::ceil_div(size<2>(TileShape{}), Int<ScaleGranularityK>{});

    static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
    static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");
    static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");

    static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
    static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");
    static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");

    static constexpr bool TransSFA = is_static<decltype(stride<1>(LayoutSFA{}))>::value ? false : true;
    static constexpr bool TransSFB = is_static<decltype(stride<1>(LayoutSFB{}))>::value ? false : true;

    using ScaleConfig = ::cutlass::detail::PPUBlockwiseScaleConfig<ScaleGranularityM, ScaleGranularityN,
                                                                   ScaleGranularityK, !TransSFA, !TransSFB>;
    using SmemLayoutAtomSFA = decltype(ScaleConfig::smem_atom_layoutSFA(TileShape{}));
    using SmemLayoutAtomSFB = decltype(ScaleConfig::smem_atom_layoutSFB(TileShape{}));

    using SmemLayoutA = decltype(tile_to_shape(
        SmemLayoutAtomA{}, make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
    using SmemLayoutB = decltype(tile_to_shape(
        SmemLayoutAtomB{}, make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

    // Broadcast views used by the default shared-memory-to-register copy.
    using SmemLayoutSFA =
        decltype(make_layout(append(shape(SmemLayoutAtomSFA{}), Int<DispatchPolicy::Stages>{}),
                             append(stride(SmemLayoutAtomSFA{}), size(filter_zeros(SmemLayoutAtomSFA{})))));
    using SmemLayoutSFB =
        decltype(make_layout(append(shape(SmemLayoutAtomSFB{}), Int<DispatchPolicy::Stages>{}),
                             append(stride(SmemLayoutAtomSFB{}), size(filter_zeros(SmemLayoutAtomSFB{})))));

    using GmemTiledCopySFA = cute::tuple_element_t<1, GmemTiledCopyPairA_>;
    using GmemTiledCopySFB = cute::tuple_element_t<1, GmemTiledCopyPairB_>;
    // Compact physical views used by AIU. Coordinates stay in logical (M/N, K) order.
    using RealSmemLayoutSFA = decltype(tile_to_shape(
        cute::tuple_element_t<1, SmemLayoutAtomPairA_>{},
        make_shape(Int<ScaleMsPerTile>{}, Int<ScaleKsPerTile>{}, Int<DispatchPolicy::Stages>{})));
    using RealSmemLayoutSFB = decltype(tile_to_shape(
        cute::tuple_element_t<1, SmemLayoutAtomPairB_>{},
        make_shape(Int<ScaleNsPerTile>{}, Int<ScaleKsPerTile>{}, Int<DispatchPolicy::Stages>{})));

    static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

    struct SharedStorage {
        cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_a;
        cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_b;
        CUTE_ALIGNAS(128)
        cute::array<ElementScale, cute::cosize_v<RealSmemLayoutSFA>> smem_SFA; // ScaleMsPerTile x PIPE_K
        CUTE_ALIGNAS(128)
        cute::array<ElementScale, cute::cosize_v<RealSmemLayoutSFB>> smem_SFB; // ScaleNsPerTile x PIPE_K
    };

    // Host side kernel arguments
    struct Arguments {
        ElementA const *ptr_A;
        StrideA dA;
        ElementB const *ptr_B;
        StrideB dB;
        uint32_t mma_promotion_interval = 4;
        ElementScale const *ptr_scale_A;
        LayoutSFA layout_SFA;
        ElementScale const *ptr_scale_B;
        LayoutSFB layout_SFB;
    };

    // Device side kernel params
    using Params = Arguments;

    // put gmem_tiled_copy here and copy desc in kernel to simplify rtc usage
    GmemTiledCopyA gmem_tiled_copy_A;
    GmemTiledCopyB gmem_tiled_copy_B;
    GmemTiledCopySFA gmem_tiled_copy_SFA;
    GmemTiledCopySFB gmem_tiled_copy_SFB;

    //
    // Methods
    //
    template <class ProblemShape>
    static constexpr Params to_underlying_arguments(ProblemShape const &_, Arguments const &args, void *workspace) {
        (void)workspace;
        return args;
    }

    template <class ProblemShape>
    static bool can_implement(ProblemShape const &problem_shape, [[maybe_unused]] Arguments const &args) {
        auto problem_shape_MNKL = append<4>(problem_shape, 1);
        auto [M, N, K, L] = problem_shape_MNKL;
        bool implementable = true;
        // We expect full tiles in K
        if (K % size<2>(TileShape{}) != 0) {
            implementable = false;
            CUTLASS_TRACE_HOST("  CAN IMPLEMENT: Problem size K is incompatible with tile size.\n");
        }
        return implementable;
    }

    template <class ProblemShape_MNKL, class BlockCoord_MNKL>
    CUTLASS_DEVICE auto load_init(ProblemShape_MNKL const &problem_shape_MNKL, BlockCoord_MNKL const &blk_coord_mnkl,
                                  Params const &params
    ) {
        using X = Underscore;

        auto [M, N, K, L] = problem_shape_MNKL;
        auto [m_coord, n_coord, _, l_coord] = blk_coord_mnkl;

        using TilerA = typename GmemTiledCopyA::Tiler_MN;
        using TilerB = typename GmemTiledCopyB::Tiler_MN;

        static constexpr bool TransA = is_static<decltype(get<1>(params.dA))>::value ? false : true;
        static constexpr bool TransB = is_static<decltype(get<1>(params.dB))>::value ? false : true;

        gmem_tiled_copy_A.desc_.template init<ElementA, TransA, get<0>(TilerA{}), get<1>(TilerA{})>(nullptr, M, K,
                                                                                                    params.dA);
        gmem_tiled_copy_B.desc_.template init<ElementB, TransB, get<0>(TilerB{}), get<1>(TilerB{})>(nullptr, N, K,
                                                                                                    params.dB);

        // update desc.ptr to current batch, use y_offset as batch will cause smaller bit wide
        // gmem_tiled_copy_A.desc_.gmem_ptr += batch_idx * get<2>(params.dA) * sizeof(ElementA);
        // gmem_tiled_copy_B.desc_.gmem_ptr += batch_idx * get<2>(params.dB) * sizeof(ElementB);

        // load init A
        Tensor mA_mkl = make_tensor(make_gmem_ptr(params.ptr_A), make_shape(M, K, L), params.dA);  // (m,k,l)
        Tensor mA_mk = make_mix_tensor_like(mA_mkl(_, _, l_coord));                                // (m,k)
        Tensor gA = local_tile(mA_mk, TileShape{}, take<0, 3>(blk_coord_mnkl), Step<_1, X, _1>{}); // (BLK_M,BLK_K,k)

        // load init B
        Tensor mB_nkl = make_tensor(make_gmem_ptr(params.ptr_B), make_shape(N, K, L), params.dB);  // (n,k,l)
        Tensor mB_nk = make_mix_tensor_like(mB_nkl(_, _, l_coord));                                // (n,k)
        Tensor gB = local_tile(mB_nk, TileShape{}, take<0, 3>(blk_coord_mnkl), Step<X, _1, _1>{}); // (BLK_N,BLK_K,k)

        auto scale_a = [&] {
            if constexpr (AG::PacketK) {
                static_assert(ScaleGranularityM == 1);
                if constexpr (AG::ScaleStripes) {
                    using StripeLayout =
                        deep_gemm::fp8_ag::PacketScaleStripes<AG::PacketK, AG::PacketPadding, AG::ScalePanelRows>;
                    static_assert(ScaleMsPerTile % StripeLayout::Rows == 0);
                }
                constexpr int RowStride = (AG::PacketK + AG::PacketPadding) / sizeof(float);
                const int row_start = int(m_coord) * ScaleMsPerTile;
                const auto *packet_scales = params.ptr_scale_A + int64_t(row_start) * RowStride;
                const int valid_scale_rows = min(int(M) - row_start, ScaleMsPerTile);
                return cute::make_tuple(packet_scales, valid_scale_rows);
            } else {
                // Each source owns a contiguous [Kgroups, M/TP] scale packet.
                auto scale_coord_m = m_coord;
                // load init scale A/B
                auto scale_m = shape<0, 1>(params.layout_SFA);
                auto scale_k = shape<1, 1>(params.layout_SFA);
                auto stride_SFA = cute::make_stride(stride<0, 1>(params.layout_SFA), stride<1, 1>(params.layout_SFA));
                auto layout_SFA = make_layout(cute::make_shape(scale_m, scale_k), stride_SFA);

                static constexpr int m_factor = cute::ceil_div(Int<ScaleGranularityM>{}, size<0>(TileShape{}));
                using TilerSFA = typename GmemTiledCopySFA::Tiler_MN;

                auto ptr_SFA = params.ptr_scale_A + l_coord * stride<2>(params.layout_SFA);
                Tensor mSFA_mk = make_tensor(make_gmem_ptr(ptr_SFA), layout_SFA);
                Tensor gSFA =
                    local_tile(make_mix_tensor_like(mSFA_mk), make_tile(Int<ScaleMsPerTile>{}, Int<ScaleKsPerTile>{}),
                               make_coord(scale_coord_m / m_factor, _));
                gmem_tiled_copy_SFA.desc_.template init<ElementScale, TransSFA, get<0>(TilerSFA{}), get<1>(TilerSFA{})>(
                    nullptr, scale_m, scale_k, stride_SFA);
                return cute::make_tuple(gSFA);
            }
        }();
        auto scale_n = shape<0, 1>(params.layout_SFB);
        auto scale_k_b = shape<1, 1>(params.layout_SFB);
        auto stride_SFB = cute::make_stride(stride<0, 1>(params.layout_SFB), stride<1, 1>(params.layout_SFB));
        auto layout_SFB = make_layout(cute::make_shape(scale_n, scale_k_b), stride_SFB);

        static constexpr int n_factor = cute::ceil_div(Int<ScaleGranularityN>{}, size<1>(TileShape{}));
        auto ptr_SFB = params.ptr_scale_B + l_coord * stride<2>(params.layout_SFB);
        Tensor mSFB_nk = make_tensor(make_gmem_ptr(ptr_SFB), layout_SFB);
        Tensor gSFB = local_tile(make_mix_tensor_like(mSFB_nk), make_tile(Int<ScaleNsPerTile>{}, Int<ScaleKsPerTile>{}),
                                 make_coord(n_coord / n_factor, _));
        using TilerSFB = typename GmemTiledCopySFB::Tiler_MN;
        gmem_tiled_copy_SFB.desc_.template init<ElementScale, TransSFB, get<0>(TilerSFB{}), get<1>(TilerSFB{})>(
            nullptr, scale_n, scale_k_b, stride_SFB);

        if constexpr (AG::PacketK) {
            return cute::make_tuple(gA, gB, get<0>(scale_a), gSFB, get<1>(scale_a));
        } else {
            return cute::make_tuple(gA, gB, get<0>(scale_a), gSFB);
        }
    }

    template <class... Ts, class FrgTensorC, class KTileIterator,
              class Readiness = deep_gemm::gemm_comm::GemmAGNoReadiness>
    CUTLASS_DEVICE void operator()(Params const &mainloop_params, cute::tuple<Ts...> const &load_inputs,
                                   FrgTensorC &accum, KTileIterator k_tile_iter, int k_tile_count, int thread_idx,
                                   char *smem_buf, Readiness const &ag = {}, int ag_row0 = 0

    ) {
        using namespace cute;

        // static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
        static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
        static_assert(rank(SmemLayoutA{}) == 3, "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
        static_assert(rank(SmemLayoutB{}) == 3, "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");

        int warp_idx = canonical_warp_idx_sync();
        int aiu_warp_group_thread_idx = warp_idx * 32;
        int warp_group_id = warp_idx / 8;

        Tensor gA = get<0>(load_inputs);
        Tensor gB = get<1>(load_inputs);

        // Construct shared memory tiles
        SharedStorage &storage = *reinterpret_cast<SharedStorage *>(smem_buf);
        Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
        Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

        CUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                   // BLK_M
        CUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                   // BLK_K
        CUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                   // BLK_N
        CUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                   // BLK_K
        CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                   // BLK_K
        CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA)); // PIPE
        CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB)); // PIPE

        // Partition the copying of A and B tiles across the threads
        auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
        auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

        Tensor tAgA = gmem_thr_copy_A.partition_S(gA); // (ACPY,ACPY_M,ACPY_K,k)
        Tensor tAsA = gmem_thr_copy_A.partition_D(sA); // (ACPY,ACPY_M,ACPY_K,PIPE)
        Tensor tBgB = gmem_thr_copy_B.partition_S(gB); // (BCPY,BCPY_N,BCPY_K,k)
        Tensor tBsB = gmem_thr_copy_B.partition_D(sB); // (BCPY,BCPY_N,BCPY_K,PIPE)

        Tensor gSFB = get<3>(load_inputs);

        auto sSFA = make_tensor(cute::make_smem_ptr(storage.smem_SFA.data()), RealSmemLayoutSFA{});
        auto sSFB = make_tensor(cute::make_smem_ptr(storage.smem_SFB.data()), RealSmemLayoutSFB{});

        auto gmem_thr_copy_SFB = gmem_tiled_copy_SFB.get_slice(thread_idx);
        Tensor tSFBgSFB = gmem_thr_copy_SFB.partition_S(gSFB);
        Tensor tSFBsSFB = gmem_thr_copy_SFB.partition_D(sSFB);

        auto copy_to_tsm = [&](auto producer_tag, int k_pipe_write, int k_idx, auto skip_b_tag) {
            constexpr int ProducerWarpIdx = decltype(producer_tag)::value;
            if constexpr (ProducerWarpIdx == 0) {
                if constexpr (!SeparateWeightProducer && !decltype(skip_b_tag)::value)
                    copy(gmem_tiled_copy_B, tBgB(_, _, _, k_idx), tBsB(_, _, _, k_pipe_write));
                if constexpr (AG::BlockwisePrefetch) {
                    ag.wait_k(ag_row0, AG::BM, k_idx * AG::BK);
                } else if constexpr (AG::ProducerWait) {
                    ag.wait_k(ag_row0, AG::BM, k_idx * AG::BK, AG::BK);
                }
                copy(gmem_tiled_copy_A, tAgA(_, _, _, k_idx), tAsA(_, _, _, k_pipe_write));
            } else if constexpr (ProducerWarpIdx == 3 && SeparateWeightProducer) {
                copy(gmem_tiled_copy_B, tBgB(_, _, _, k_idx), tBsB(_, _, _, k_pipe_write));
            } else if constexpr (ProducerWarpIdx == 1 || ProducerWarpIdx == 2) {
                if constexpr (ProducerWarpIdx == 1)
                    copy(gmem_tiled_copy_SFB, tSFBgSFB(_, _, _, k_idx), tSFBsSFB(_, _, _, k_pipe_write));
                // A two-warp CTA combines the two scale producers on its second warp.
                if constexpr (ProducerWarpIdx == 2 || (ProducerWarpIdx == 1 && NumThreadsPerCTA == 64)) {
                    if constexpr (AG::BlockwisePrefetch) {
                        ag.wait_k(ag_row0, AG::BM, k_idx * AG::BK);
                    } else if constexpr (AG::ProducerWait) {
                        ag.wait_k(ag_row0, AG::BM, k_idx * AG::BK, 1);
                    }
                    if constexpr (AG::PacketK) {
                        const auto *packet_scales = get<2>(load_inputs);
                        const int valid_scale_rows = get<4>(load_inputs);
                        const int lane = thread_idx % 32;
                        if constexpr (AG::ScaleStripes == 2) {
                            using Layout = deep_gemm::fp8_ag::PacketScaleStripes<AG::PacketK, AG::PacketPadding,
                                                                                 AG::ScalePanelRows>;
                            constexpr int Vector = sizeof(uint4) / sizeof(float);
                            CUTE_STATIC_ASSERT_V(stride<0>(sSFA) == _1{});
                            CUTLASS_PRAGMA_UNROLL
                            for (int index = lane * Vector; index < ScaleMsPerTile * ScaleKsPerTile;
                                 index += 32 * Vector) {
                                const int row = index % ScaleMsPerTile, group = index / ScaleMsPerTile;
                                const bool valid = row < valid_scale_rows;
                                const int offset = valid ? Layout::offset(row, k_idx * ScaleKsPerTile + group) : 0;
                                const auto *packed = reinterpret_cast<const uint4 *>(packet_scales + offset);
                                auto *shared = reinterpret_cast<uint4 *>(&sSFA(row, group, k_pipe_write));
                                cute::PPU_CP_ASYNC_CACHEALWAYS_ZFILL<uint4>::copy(*packed, *shared, valid);
                            }
                        } else {
                            for (int index = lane; index < ScaleMsPerTile * ScaleKsPerTile; index += 32) {
                                const int row = index % ScaleMsPerTile, group = index / ScaleMsPerTile;
                                const int k_group = k_idx * ScaleKsPerTile + group;
                                const auto offset = [&] {
                                    if constexpr (AG::ScaleStripes) {
                                        using Layout =
                                            deep_gemm::fp8_ag::PacketScaleStripes<AG::PacketK, AG::PacketPadding,
                                                                                  AG::ScalePanelRows>;
                                        return int64_t(Layout::offset(row, k_group));
                                    } else {
                                        constexpr int RowStride = (AG::PacketK + AG::PacketPadding) / sizeof(float);
                                        return int64_t(row) * RowStride + k_group;
                                    }
                                }();
                                sSFA(row, group, k_pipe_write) = row < valid_scale_rows ? packet_scales[offset] : 0.0f;
                            }
                        }
                    } else {
                        auto gmem_thr_copy_SFA = gmem_tiled_copy_SFA.get_slice(thread_idx);
                        Tensor tSFAgSFA = gmem_thr_copy_SFA.partition_S(get<2>(load_inputs));
                        Tensor tSFAsSFA = gmem_thr_copy_SFA.partition_D(sSFA);
                        copy(gmem_tiled_copy_SFA, tSFAgSFA(_, _, _, k_idx), tSFAsSFA(_, _, _, k_pipe_write));
                    }
                }
            }
        };

        if constexpr (AG::PrefetchAllB) {
            // All prologue B tiles share the first async group. Its first wait therefore
            // also guarantees that the future B slots are ready before their A slots.
            // No stage is reused until the normal MMA consumer retires it.
            auto prefetch_iter = k_tile_iter;
            int prefetch_count = k_tile_count;
            CUTLASS_PRAGMA_UNROLL
            for (int pipe = 0; pipe < DispatchPolicy::Stages - 1; ++pipe) {
                if (prefetch_count > 0) {
                    if (warp_idx == 0)
                        copy(gmem_tiled_copy_B, tBgB(_, _, _, *prefetch_iter), tBsB(_, _, _, pipe));
                    ++prefetch_iter;
                }
                --prefetch_count;
            }
        }
        // Start async loads for all pipes but the last
        CUTLASS_PRAGMA_UNROLL
        for (int k_pipe = 0; k_pipe < DispatchPolicy::Stages - 1; ++k_pipe) {
            if (k_tile_count > 0) {
                // Every producer uses its own async groups within physical warp group 0.
                if (warp_idx == 0) {
                    copy_to_tsm(Int<0>{}, k_pipe, *k_tile_iter, Int<AG::PrefetchAllB>{});
                } else if (warp_idx == 1) {
                    copy_to_tsm(Int<1>{}, k_pipe, *k_tile_iter, Int<0>{});
                } else if (warp_idx == 2) {
                    copy_to_tsm(Int<2>{}, k_pipe, *k_tile_iter, Int<0>{});
                }
                if constexpr (SeparateWeightProducer) {
                    if (warp_idx == 3)
                        copy_to_tsm(Int<3>{}, k_pipe, *k_tile_iter, Int<0>{});
                }
                ++k_tile_iter;
            }
            cp_async_fence();
            --k_tile_count;
        }

        //
        // MMA Atom partitioning
        //

        // Tile MMA compute thread partitions and allocate accumulators
        TiledMma tiled_mma;
        auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, _0{})); // (MMA,MMA_M,MMA_K)
        Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, _0{})); // (MMA,MMA_N,MMA_K)

        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum)); // MMA_M
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum)); // MMA_N
        CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));  // MMA_K

        using EngineAccum = typename FrgTensorC::engine_type;
        using LayoutAccum = typename FrgTensorC::layout_type;
        MixAccumulation<EngineAccum, LayoutAccum, ElementAccumulator> accumulation(accum, ScalePromotionInterval,
                                                                                   size<2>(tCrA));

        //
        // Copy Atom retiling
        //
        auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
        auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(aiu_warp_group_thread_idx);
        Tensor tCsA = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA)); // (CPY,CPY_M,CPY_K,PIPE)

        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);         // (CPY,CPY_M,CPY_K)
        CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view)); // CPY_M
        CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view)); // CPY_K

        auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
        auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(aiu_warp_group_thread_idx);
        Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB)); // (CPY,CPY_N,CPY_K,PIPE)
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);              // (CPY,CPY_N,CPY_K)
        CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));      // CPY_N
        CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));      // CPY_K

        // Block scaling
        auto layout_sSFA_copy =
            make_layout(make_shape(shape<0>(SmemLayoutSFA{}), get<1>(TileShape{}),
                                   make_shape(shape<1>(SmemLayoutSFA{}), shape<2>(SmemLayoutSFA{}))),
                        make_stride(stride<0>(SmemLayoutSFA{}), _0{},
                                    make_stride(stride<1>(SmemLayoutSFA{}), stride<2>(SmemLayoutSFA{}))));
        auto layout_sSFB_copy =
            make_layout(make_shape(get<0>(TileShape{}), shape<0>(SmemLayoutSFB{}),
                                   make_shape(shape<1>(SmemLayoutSFB{}), shape<2>(SmemLayoutSFB{}))),
                        make_stride(_0{}, stride<0>(SmemLayoutSFB{}),
                                    make_stride(stride<1>(SmemLayoutSFB{}), stride<2>(SmemLayoutSFB{}))));
        Tensor sSFA_copy = make_tensor(cute::make_smem_ptr(storage.smem_SFA.data()), layout_sSFA_copy);
        Tensor sSFB_copy = make_tensor(cute::make_smem_ptr(storage.smem_SFB.data()), layout_sSFB_copy);

        Tensor tCsSFA = tiled_mma.get_slice(thread_idx).partition_C(sSFA_copy);
        Tensor tCsSFB = tiled_mma.get_slice(thread_idx).partition_C(sSFB_copy);
        const auto scale_fragment_a = tCsSFA(_, _, _, _0{});
        const auto scale_fragment_b = tCsSFB(_, _, _, _0{});
        Tensor tCrSFA = make_fragment_like<ElementScale>(scale_fragment_a);
        Tensor tCrSFB = make_fragment_like<ElementScale>(scale_fragment_b);
        // An MMA thread may see only one weight scale even when the CTA
        // covers multiple N128 groups. Combine scales once per value.
        constexpr bool SingleAScale = ScaleMsPerTile == 1 ||
            decltype(size(filter_zeros(scale_fragment_a)))::value == 1;
        constexpr bool SingleBScale = ScaleNsPerTile == 1 ||
            decltype(size(filter_zeros(scale_fragment_b)))::value == 1;

        //
        // PIPELINED MAIN LOOP
        //

        // Current pipe index in smem to read from
        int smem_pipe_read = 0;
        // Current pipe index in smem to write to
        int smem_pipe_write = DispatchPolicy::Stages - 1;

        int smem_scale_pipe_read = smem_pipe_read;

        Tensor tCsA_p = tCsA(_, _, _, smem_pipe_read);
        Tensor tCsB_p = tCsB(_, _, _, smem_pipe_read);

        // Size of the register pipeline
        auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
        auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);
        auto K_BLOCK_GROUP = K_BLOCK_MAX / Int<ScaleKsPerTile>{};

        // PREFETCH register pipeline
        if (K_BLOCK_MAX > 1) {
            // Wait until our first prefetched tile is loaded in
            cp_async_wait<DispatchPolicy::Stages - 2>();
            BlockSync::sync();

            // Prefetch the first rmem from the first k-tile
            copy(smem_tiled_copy_A, tCsA_p(_, _, _0{}), tCrA_copy_view(_, _, _0{}));
            copy(smem_tiled_copy_B, tCsB_p(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
            copy(tCsSFA(_, _, _, make_coord(_0{}, _0{})), tCrSFA);
            copy(tCsSFB(_, _, _, make_coord(_0{}, _0{})), tCrSFB);
        }
        if constexpr (WarpInterleaving) {
            if (warp_group_id == 1) {
                __ppu_barrier_arrive(5, NumThreadsPerCTA, 0);
            }
        }

        // Specialize barrier IDs by group while preserving the shared loop body.
        auto run_group = [&](auto group_tag, auto producer_tag) {
            constexpr int WarpGroupId = decltype(group_tag)::value;
            auto preprocess_scale = [&]() {
                if constexpr (WarpInterleaving) {
                    __ppu_barrier_sync(5 + WarpGroupId, NumThreadsPerCTA, 0); // group 0 wait bar 5, group 1 wait bar 6
                }
                clear(accumulation());
                if constexpr (SingleAScale && SingleBScale) {
                    tCrSFA(_0{}) = tCrSFA(_0{}) * tCrSFB(_0{});
                }
                if constexpr (!SingleAScale && SingleBScale) {
                    ElementScale scale_b = tCrSFB(_0{});
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < size(filter_zeros(tCrSFA)); i++) {
                        filter_zeros(tCrSFA)(i) = filter_zeros(tCrSFA)(i) * scale_b;
                    }
                }
                if constexpr (SingleAScale && !SingleBScale) {
                    ElementScale scale_a = tCrSFA(_0{});
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < size(filter_zeros(tCrSFB)); i++) {
                        filter_zeros(tCrSFB)(i) = filter_zeros(tCrSFB)(i) * scale_a;
                    }
                }
            };

            auto process_scale_and_copy = [&](int k_pipe_read, int k_idx = _0{}) {
                if constexpr (WarpInterleaving) {
                    __ppu_barrier_arrive(6 - WarpGroupId, NumThreadsPerCTA, 0);
                }
                // Block scale the accumulators with reg tensor `tCrSFA` and `tCrSFB`
                if constexpr (SingleAScale && SingleBScale) {
                    ElementScale scale_ab = tCrSFA(_0{});
                    accumulation.scale(scale_ab);
                }
                if constexpr (!SingleAScale && SingleBScale) {
                    accumulation.scale(tCrSFA);
                }
                if constexpr (SingleAScale && !SingleBScale) {
                    accumulation.scale(tCrSFB);
                }
                if constexpr (!SingleAScale && !SingleBScale) {
                    accumulation.scale(tCrSFA, tCrSFB);
                }

                copy(tCsSFB(_, _, _, make_coord(k_idx, k_pipe_read)), tCrSFB);
                copy(tCsSFA(_, _, _, make_coord(k_idx, k_pipe_read)), tCrSFA);
            };

            CUTLASS_PRAGMA_NO_UNROLL
            while (k_tile_count > -(DispatchPolicy::Stages - 1)) {
                // Pipeline the outer products with a static for loop.
                //
                // Note, the for_each() function is required here to ensure `k_block` is of type Int<x>.
                for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
                    if (k_block == K_BLOCK_MAX - 1) {
                        // Slice the smem_pipe_read smem
                        tCsA_p = tCsA(_, _, _, smem_pipe_read);
                        tCsB_p = tCsB(_, _, _, smem_pipe_read);

                        // Commit the smem for smem_pipe_read
                        cp_async_wait<DispatchPolicy::Stages - 2>();
                        if constexpr (WarpInterleaving) {
                            __ppu_barrier_sync(3 + WarpGroupId, NumThreadsPerCTA / 2, 0); // warp group sync
                        } else {
                            BlockSync::sync();
                        }
                    }
                    if (k_block % K_BLOCK_GROUP == 0) {
                        preprocess_scale();
                    }
                    // Load A, B shmem->regs for k_block+1
                    auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX; // static
                    copy(smem_tiled_copy_A, tCsA_p(_, _, k_block_next), tCrA_copy_view(_, _, k_block_next));
                    copy(smem_tiled_copy_B, tCsB_p(_, _, k_block_next), tCrB_copy_view(_, _, k_block_next));

                    CUTLASS_PRAGMA_UNROLL
                    for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
                        auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
                        // Transform before compute
                        cute::transform(tCrA(_, _, atom_idx), TransformA{});
                        cute::transform(tCrB(_, _, atom_idx), TransformB{});
                        // gemm for one tiled_mma atom on K
                        cute::gemm(tiled_mma, tCrA(_, _, atom_idx), tCrB(_, _, atom_idx), accumulation());
                    }
                    // Issue the next tile after the first MMA block.
                    if (k_block == 0) {
                        copy_to_tsm(producer_tag, smem_pipe_write, *k_tile_iter, Int<0>{});
                        cp_async_fence();

                        // Advance the tile
                        --k_tile_count;
                        if (k_tile_count > 0) {
                            ++k_tile_iter;
                        }

                        // Advance the pipe before the last-block wait.
                        smem_pipe_write = smem_pipe_read;
                        ++smem_pipe_read;
                        smem_pipe_read = (smem_pipe_read == DispatchPolicy::Stages) ? 0 : smem_pipe_read;
                    }
                    if constexpr (ScaleKsPerTile > 1) {
                        if (k_block_next % K_BLOCK_GROUP == 0) { // ctaK = 256
                            // A BK512 tile has four scale groups. Stay on its read stage
                            // until the group index wraps, after the A/B pipeline advances.
                            if (k_block_next == 0)
                                smem_scale_pipe_read = smem_pipe_read;
                            process_scale_and_copy(smem_scale_pipe_read,
                                                   k_block_next / K_BLOCK_GROUP * ScaleGranularityK);
                        }
                    } else { // ctaK = 128
                        if (k_block_next == 0) {
                            process_scale_and_copy(smem_pipe_read);
                        }
                    }
                }); // for_each
            }
        };

        // Non-producer warps keep their original physical group; -1 disables gmem copies.
        auto run_non_producer = [&]() {
            if constexpr (WarpInterleaving) {
                if (warp_group_id == 0) {
                    run_group(Int<0>{}, Int<-1>{});
                } else {
                    run_group(Int<1>{}, Int<-1>{});
                }
            } else {
                run_group(Int<0>{}, Int<-1>{});
            }
        };

        // Select a producer role once, before entering the steady-state loop.
        switch (warp_idx) {
        case 0:
            run_group(Int<0>{}, Int<0>{});
            break; // A/B
        case 1:
            run_group(Int<0>{}, Int<1>{});
            break; // SFB
        case 2:
            run_group(Int<0>{}, Int<2>{});
            break; // SFA
        case 3:
            if constexpr (SeparateWeightProducer)
                run_group(Int<0>{}, Int<3>{});
            else
                run_non_producer();
            break;
        default:
            run_non_producer();
            break;
        }
        if constexpr (WarpInterleaving) {
            if (warp_group_id == 0) {
                __ppu_barrier_sync(5, NumThreadsPerCTA, 0);
            }
        }

        cp_async_wait<0>();
        BlockSync::sync();
    }
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <class Native, class AG = deep_gemm::gemm_comm::Fp8GemmNoAG,
          class BlockSync = deep_gemm::gemm_comm::GemmCommBlockSync>
struct RebindFp8SlabMma;
template <class AG, class BlockSync, typename Arch, int Stages_, class TileShape_, class ElementA_, class StridePairA_,
          class ElementB_, class StridePairB_, class TiledMma_, class GmemTiledCopyPairA_, class SmemLayoutAtomPairA_,
          class SmemCopyAtomA_, class TransformA_, class GmemTiledCopyPairB_, class SmemLayoutAtomPairB_,
          class SmemCopyAtomB_, class TransformB_>
struct RebindFp8SlabMma<
    CollectiveMma<Arch, MainloopWithScalePPUAiu<Stages_, KernelAiuMultistageWithBlockWiseScale>, TileShape_, ElementA_,
                  StridePairA_, ElementB_, StridePairB_, TiledMma_, GmemTiledCopyPairA_, SmemLayoutAtomPairA_,
                  SmemCopyAtomA_, TransformA_, GmemTiledCopyPairB_, SmemLayoutAtomPairB_, SmemCopyAtomB_, TransformB_>,
    AG, BlockSync> {
    using type = Fp8SlabMma<AG, BlockSync, Arch, Stages_, TileShape_, ElementA_, StridePairA_, ElementB_, StridePairB_,
                            TiledMma_, GmemTiledCopyPairA_, SmemLayoutAtomPairA_, SmemCopyAtomA_, TransformA_,
                            GmemTiledCopyPairB_, SmemLayoutAtomPairB_, SmemCopyAtomB_, TransformB_>;
};

} // namespace cutlass::gemm::collective

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace deep_gemm::gemm_comm {

namespace detail {

// Keep the native mainloop and replace only its B-scale copy operand.
// BN192 uses three internal N64 slots backed by the original W128 scales.
template <class NativeCopy>
struct Fp8BlockwiseSfbCopy {
    using Tiler_MN = typename NativeCopy::Tiler_MN;

    struct Descriptor {
        int n64, k128;

        template <class Element, bool Trans, int TileN, int TileK, class Stride>
        CUTLASS_DEVICE void init(void*, int n, int k, Stride const&) {
            static_assert(!Trans);
            n64 = n;
            k128 = k;
        }
    } desc_;

    const float* scales;
    int n64_begin;

    struct Slice {
        template <class Engine, class Layout>
        CUTLASS_DEVICE auto partition_S(cute::Tensor<Engine, Layout> const& tensor) const {
            // Carry the K-scale index instead of forming addresses in a fictitious N64 allocation.
            return cute::make_counting_tensor(cute::make_layout(
                cute::make_shape(cute::_1{}, cute::_3{}, cute::_1{}, cute::size<2>(tensor)),
                cute::make_stride(cute::_0{}, cute::_0{}, cute::_0{}, cute::_1{})));
        }

        template <class Engine, class Layout>
        CUTLASS_DEVICE auto partition_D(cute::Tensor<Engine, Layout> const& tensor) const {
            return cute::make_tensor(tensor.data(), cute::make_layout(
                cute::prepend(cute::shape(tensor), cute::_1{}),
                cute::prepend(cute::stride(tensor), cute::_0{})));
        }
    };

    CUTLASS_DEVICE Slice get_slice(int) const { return {}; }
};

struct SfbCopyPredicate {
    bool valid;
    CUTLASS_DEVICE bool operator()() const { return valid; }
};

template <class NativeCopy, class SrcEngine, class SrcLayout, class DstEngine, class DstLayout>
CUTLASS_DEVICE void copy(Fp8BlockwiseSfbCopy<NativeCopy> const& operand,
                        cute::Tensor<SrcEngine, SrcLayout> const& src,
                        cute::Tensor<DstEngine, DstLayout>& dst) {
    const int lane = threadIdx.x % 32;
    if (lane < 3) {
        const int n64 = operand.n64_begin + lane;
        const int k128 = src(0, 0, 0);
        const bool valid = n64 < operand.desc_.n64 && k128 >= 0 && k128 < operand.desc_.k128;
        const float* ptr = operand.scales + (valid ? (n64 / 2) * operand.desc_.k128 + k128 : 0);
        auto src_one = cute::make_tensor(cute::make_gmem_ptr(ptr), cute::Layout<cute::Shape<cute::_1>>{});
        auto dst_one = cute::make_tensor(cute::make_smem_ptr(&dst(0, lane, 0)),
                                         cute::Layout<cute::Shape<cute::_1>>{});
        using Atom = cute::Copy_Atom<cute::PPU_CP_ASYNC_CACHEALWAYS_ZFILL<float>, float>;
        cute::copy_if(Atom{}, SfbCopyPredicate{valid}, src_one, dst_one);
    }
}

template <class Native>
struct WithFp8BlockwiseSfbCopy;

template <class Arch, class Policy, class Tile, class A, class StrideA, class B, class StrideB,
          class Mma, class CopyA, class SmemA, class SmemCopyA, class TransformA,
          class CopyB, class SmemB, class SmemCopyB, class TransformB>
struct WithFp8BlockwiseSfbCopy<cutlass::gemm::collective::CollectiveMma<
    Arch, Policy, Tile, A, StrideA, B, StrideB, Mma,
    CopyA, SmemA, SmemCopyA, TransformA, CopyB, SmemB, SmemCopyB, TransformB>> {
    using Type = cutlass::gemm::collective::CollectiveMma<
        Arch, Policy, Tile, A, StrideA, B, StrideB, Mma,
        CopyA, SmemA, SmemCopyA, TransformA,
        cute::tuple<cute::tuple_element_t<0, CopyB>, Fp8BlockwiseSfbCopy<cute::tuple_element_t<1, CopyB>>>,
        SmemB, SmemCopyB, TransformB>;
};
} // namespace detail

template <class Native, class BlockSync = GemmCommBlockSync>
struct Fp8BlockwiseSfbMainloop
    : cutlass::gemm::collective::RebindFp8SlabMma<typename detail::WithFp8BlockwiseSfbCopy<Native>::Type, Fp8GemmNoAG,
                                                  BlockSync>::type {
    using Base =
        typename cutlass::gemm::collective::RebindFp8SlabMma<typename detail::WithFp8BlockwiseSfbCopy<Native>::Type,
                                                             Fp8GemmNoAG, BlockSync>::type;
    static_assert(Base::ScaleGranularityN == 64 && Base::ScaleGranularityK == 128 && Base::blockK == 128);
    static_assert(!Base::TransSFB && Base::ScaleNsPerTile == 3);

    template <class ProblemShape, class BlockCoord>
    CUTLASS_DEVICE auto load_init(ProblemShape const& shape, BlockCoord const& coord,
                                 typename Base::Params const& params) {
        this->gmem_tiled_copy_SFB.scales = params.ptr_scale_B;
        this->gmem_tiled_copy_SFB.n64_begin = int(cute::get<1>(coord)) * Base::ScaleNsPerTile;
        return Base::load_init(shape, coord, params);
    }
};

#if __HGGC_ARCH__ == 150
// A complete raw packet stays within one M tile, including a masked tail.
template <int M, int World, int BM>
constexpr bool has_two_owner_destinations() {
    constexpr int LM = M / World;
    if constexpr (BM <= LM + math::constexpr_gcd(BM, LM))
        return true;
    if constexpr (LM < BM && BM < 2 * LM) {
        for (int first = 0; first < M; first += BM) {
            const int last = first + BM < M ? first + BM - 1 : M - 1;
            if (last / LM - first / LM > 1)
                return false;
        }
        return true;
    }
    return false;
}

// These tile and owner strides allow at most two destinations.
struct BlockwiseOwnerAddresses {
    int64_t first_peer, last_peer, stride;
    int first_owner;
    __device__ int64_t peer(int owner) const { return owner == first_owner ? first_peer : last_peer; }
    __device__ int64_t phase_elements() const { return stride; }
};

// Cache the small peer table when one producer tile spans several owners.
struct BlockwisePeerTable {
    int64_t peer0, peer1, peer2, peer3, stride;
    __device__ int64_t peer(int owner) const {
        return owner < 2 ? (owner == 0 ? peer0 : peer1) : (owner == 2 ? peer2 : peer3);
    }
    __device__ int64_t phase_elements() const { return stride; }
};

template <int M, int N, int World, int Rank, class Acc, class Mma, class Shape>
__device__ __forceinline__ bool store_full_owner_tile(GemmRSState state, int epoch, const Acc& acc,
                                                      Mma mma, Shape shape, int mt, int nt) {
    using namespace cute;
    constexpr int BM = size<0>(Shape{}), BN = size<1>(Shape{}), LocalM = M / World;
    static_assert(LocalM >= BM && N % BN == 0);
    const int row = int(__ppu_read_firstlane(unsigned(mt))) * BM;
    const int owner = row / LocalM;
    const int owner_begin = owner * LocalM;
    if (row + BM > owner_begin + LocalM)
        return false;

    const int64_t phase = int64_t((epoch - 1) & 1) * state.phase_elements() / 2;
    const int packet_row = row / 16 - owner_begin / 16;
    auto* base = reinterpret_cast<uint32_t*>(state.peer(owner)) + phase +
                 int64_t(Rank) * GemmRSPackets<LocalM>::StorageRows * N / 2 +
                 (packet_row * (N / 16) + int(__ppu_read_firstlane(unsigned(nt))) * (BN / 16)) * 128;
    const auto coordinates =
        mma.get_slice((threadIdx.x / 32) * 32).partition_C(make_identity_tensor(take<0, 2>(shape)));
    const auto store = [&](auto remote) {
#pragma unroll
        for (int i = 0; i < size(Acc{}) / 8; ++i) {
            const auto point = coordinates(i * 8);
            auto* target = base + (get<0>(point) / 16 * (N / 16) + get<1>(point) / 16) * 128;
            const auto packet = pack_accumulator_packet(acc, i * 8);
            if constexpr (decltype(remote)::value)
                __ppu_remote_store_bulk_ncp_b32x4(target, packet);
            else
                __ppu_global_store_bulk_b32x4(target, packet);
        }
    };
    if (owner == Rank)
        store(std::false_type{});
    else
        store(std::true_type{});
    return true;
}
#endif

// Reuse native arithmetic, storage and parameter layouts. Only the scheduler,
// output transport and reduction differ from the ordinary dense GEMM.
template <class Problem, class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_,
          bool kEnableSboOverlap, bool kUseNStageKernel>
class Fp8BlockwiseGemmRS {
  public:
    static constexpr bool RefinedScales = cute::size<1>(typename CollectiveMainloop_::TileShape{}) == 192;
    using CollectiveMainloop = std::conditional_t<
        RefinedScales, Fp8BlockwiseSfbMainloop<CollectiveMainloop_, GemmRSBlockSync>,
        typename cutlass::gemm::collective::RebindFp8SlabMma<CollectiveMainloop_, Fp8GemmNoAG, GemmRSBlockSync>::type>;
    static_assert(sizeof(typename CollectiveMainloop::Params) == sizeof(typename CollectiveMainloop_::Params));
    static_assert(alignof(typename CollectiveMainloop::Params) == alignof(typename CollectiveMainloop_::Params));
    using RefinedParams = typename CollectiveMainloop::Params;
    using NativeParams = typename CollectiveMainloop_::Params;
    static_assert(offsetof(RefinedParams, ptr_scale_B) == offsetof(NativeParams, ptr_scale_B));
    static_assert(offsetof(RefinedParams, layout_SFB) == offsetof(NativeParams, layout_SFB));
    static_assert(sizeof(typename CollectiveMainloop::SharedStorage) ==
                  sizeof(typename CollectiveMainloop_::SharedStorage));
    using Base = DeepGemmUniversal<ProblemShape_, CollectiveMainloop, CollectiveEpilogue_, TileScheduler_,
                                   kEnableSboOverlap, kUseNStageKernel>;
    static_assert(!kEnableSboOverlap && !kUseNStageKernel);
    static_assert(TileScheduler_::GEMM_TYPE == GemmType::Normal);
    using ProblemShape = typename Base::ProblemShape;
    using TileShape = typename Base::TileShape;
    using TiledMma = typename Base::TiledMma;
    using TileScheduler = typename Base::TileScheduler;
    using ElementA = typename Base::ElementA;
    using ElementB = typename Base::ElementB;
    using ElementScale = typename Base::ElementScale;
    using LayoutSFA = typename Base::LayoutSFA;
    using MainloopParams = typename CollectiveMainloop::Params;
    using SharedStorage = typename Base::SharedStorage;
    using Params = typename Base::Params;
    static_assert(Problem::SharedBytes >= Base::SharedStorageSize);
    static constexpr int SharedStorageSize = Problem::SharedBytes;
    static constexpr int MaxThreadsPerBlock = Base::MaxThreadsPerBlock;
    static constexpr int MinBlocksPerMultiprocessor = Base::MinBlocksPerMultiprocessor;

    CUTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
        using namespace cute;
        constexpr int M = Problem::M, N = TileScheduler::SHAPE_N, K = TileScheduler::SHAPE_K;
        constexpr int World = Problem::World, Rank = Problem::Rank;
        GemmRSState state{static_cast<const int64_t*>(params.workspace)};
        const int epoch = begin_epoch(state, smem_buf);
        auto scheduler_params = params.scheduler;
        scheduler_params.shape_m = M;
        TileScheduler scheduler{scheduler_params};
        auto tile_shape = TileShape{};
        auto strides = make_stride(make_stride(_0{}, _1{}), make_stride(_0{}, M));
        uint32_t mt, nt;
#pragma clang loop licm(disable)
        while (scheduler.fetch_next_work(mt, nt)) {
            constexpr int RowTile = size<0>(TileShape{});
            // Spread the short final row tile across different N columns.
            constexpr bool Stagger = World > 2 && M / World % 16 == 0 && 2 * RowTile < M && M < 3 * RowTile;
            mt = owner_balanced_m_tile<M, World, Rank, RowTile>(mt, Stagger ? nt : 0);
            const ElementA* ptr_a = reinterpret_cast<const ElementA*>(params.mainloop.ptr_A);
            const ElementB* ptr_b = reinterpret_cast<const ElementB*>(params.mainloop.ptr_B);
            auto scale_layout = make_layout(
                make_shape(make_shape(Int<1>{}, M), make_shape(Int<128>{}, cute::ceil_div(K, 128))), strides);
            LayoutSFA layout_sfa = make_layout(append(shape(scale_layout), 1),
                                               append(stride(scale_layout), size(filter_zeros(scale_layout))));
            MainloopParams mainloop_params = {ptr_a,
                                              params.mainloop.dA,
                                              ptr_b,
                                              params.mainloop.dB,
                                              4,
                                              reinterpret_cast<const ElementScale*>(params.mainloop.ptr_scale_A),
                                              layout_sfa,
                                              reinterpret_cast<const ElementScale*>(params.mainloop.ptr_scale_B),
                                              params.mainloop.layout_SFB};
            CollectiveMainloop mainloop;
            auto inputs = mainloop.load_init(ProblemShape{M, N, K, 1}, make_coord(mt, nt, _, 0), mainloop_params);
            Tensor gA = get<0>(inputs);
            TiledMma mma;
            Tensor acc = partition_fragment_C(mma, take<0, 2>(tile_shape));
            clear(acc);
            auto k_iter = make_coord_iterator(shape<2>(gA));
            const int k_count = size<2>(gA);
            mainloop(mainloop_params, inputs, acc, k_iter, k_count, int(threadIdx.x), smem_buf);
#if __HGGC_ARCH__ == 150
            constexpr int LocalM = M / World, BM = size<0>(TileShape{});
            // Reuse the peer address when generic packets can cross a shard boundary.
            if constexpr (World > 1 && LocalM >= BM && N % size<1>(TileShape{}) == 0 &&
                          (World == 2 || !GemmRSPackets<LocalM>::Aligned)) {
                if (store_full_owner_tile<M, N, World, Rank>(state, epoch, acc, mma, tile_shape, mt, nt))
                    continue;
            }
            else if constexpr ((World == 2 || World == 4) && M > BM && LocalM >= 16 && BM % LocalM != 0 &&
                          has_two_owner_destinations<M, World, BM>()) {
                const int top = int(__ppu_read_firstlane(unsigned(mt))) * BM;
                const int first = World == 2 ? 0 : top / LocalM;
                const int last = World == 2 ? 1 : (min(top + BM, M) - 1) / LocalM;
                const auto first_peer = state.peer(first);
                BlockwiseOwnerAddresses destinations{first_peer, first == last ? first_peer : state.peer(last),
                                                       state.phase_elements(), first};
                store_packets<M, N, World, Rank, Problem::CompactMinM>(destinations, epoch, acc, mma, tile_shape, mt, nt, smem_buf);
                continue;
            } else if constexpr (World == 4 && M > BM && LocalM >= 16 && BM % LocalM != 0 &&
                                 !has_two_owner_destinations<M, World, BM>()) {
                const BlockwisePeerTable peers{state.peer(0), state.peer(1), state.peer(2), state.peer(3),
                                               state.phase_elements()};
                store_packets<M, N, World, Rank, Problem::CompactMinM>(peers, epoch, acc, mma, tile_shape, mt, nt, smem_buf);
                continue;
            }
#endif
            store_packets<M, N, World, Rank, Problem::CompactMinM>(state, epoch, acc, mma, tile_shape, mt, nt, smem_buf);
        }
        finish_tiles<M, N, World, Rank, size<0>(TileShape{}), size<1>(TileShape{}), Problem::CompactMinM>(
            state, epoch, reinterpret_cast<__ppu_bfloat16*>(params.epilogue.ptr_D), smem_buf);
    }
};

} // namespace deep_gemm::gemm_comm

namespace deep_gemm::gemm_comm {
using namespace cute;
using cutlass::KernelHardwareInfo;

template <class AG, class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_,
          bool kEnableSboOverlap = false, bool kUseNStageKernel = false, bool kUseReplicaWeights = false>
class Fp8BlockwiseAGGemm;

template <class AG, class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_,
          bool kEnableSboOverlap, bool kUseReplicaWeights>
class Fp8BlockwiseAGGemm<AG, ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, kEnableSboOverlap,
                         false, kUseReplicaWeights>
    : public DeepGemmUniversal<ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_,
                               kEnableSboOverlap, false, kUseReplicaWeights> {
    using Base = DeepGemmUniversal<ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_,
                                   kEnableSboOverlap, false, kUseReplicaWeights>;

  public:
    //
    // Type Aliases
    //
    using ProblemShape = ProblemShape_;
    static_assert(cute::rank(ProblemShape{}) == 3 or cute::rank(ProblemShape{}) == 4,
                  "ProblemShape{} should be <M,N,K> or <M,N,K,L>");
    // Mainloop derived types
    using CollectiveMainloop = CollectiveMainloop_;
    using TileShape = typename CollectiveMainloop::TileShape;
    using TiledMma = typename CollectiveMainloop::TiledMma;
    using ArchTag = typename CollectiveMainloop::ArchTag;
    using ElementA = typename CollectiveMainloop::ElementA;
    using StrideA = typename CollectiveMainloop::StrideA;
    using ElementB = typename CollectiveMainloop::ElementB;
    using StrideB = typename CollectiveMainloop::StrideB;
    using ElementScale = typename CollectiveMainloop::ElementScale;
    using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
    using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
    using ClusterShape = typename DispatchPolicy::ClusterShape;
    using MainloopArguments = typename CollectiveMainloop::Arguments;
    using MainloopParams = typename CollectiveMainloop::Params;

    // Epilogue derived types
    using CollectiveEpilogue = CollectiveEpilogue_;
    using ElementC = typename CollectiveEpilogue::ElementC;
    using StrideC = typename CollectiveEpilogue::StrideC;
    using ElementD = typename CollectiveEpilogue::ElementD;
    using StrideD = typename CollectiveEpilogue::StrideD;
    using EpilogueArguments = typename CollectiveEpilogue::Arguments;
    using EpilogueParams = typename CollectiveEpilogue::Params;

    using TileScheduler = TileScheduler_;
    using TileSchedulerArguments = typename TileScheduler::Arguments;
    using TileSchedulerParams = typename TileScheduler::Params;
    using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;

    using LayoutSFA = typename CollectiveMainloop::LayoutSFA;
    static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));

    static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
    static constexpr uint32_t NumMmaWarpGroups = 1;
    static constexpr uint32_t N_PREFETCH_CACHELINE =
        cute::ceil_div(TileScheduler::kNumGroups, 32); // numGroups * sizeof(int) / 128 Byte = cacheline

    using typename Base::SharedStorage;

    static constexpr int SharedStorageSize = sizeof(SharedStorage);

    using typename Base::StandardArguments;

    using typename Base::ExtendedArguments;

    using Arguments = std::conditional_t<kUseReplicaWeights, ExtendedArguments, StandardArguments>;

    using typename Base::StandardParams;

    using typename Base::ExtendedParams;

    using Params = std::conditional_t<kUseReplicaWeights, ExtendedParams, StandardParams>;

    // Convert to underlying arguments. In this case, a simple copy for the aliased type.

    using Base::to_underlying_arguments;

    using Base::can_implement;

    using Base::get_workspace_size;

    using Base::initialize_workspace;

    // Computes the kernel launch grid shape based on runtime parameters

    using Base::get_grid_shape;

    using Base::get_block_shape;

    CUTLASS_DEVICE
    void operator()(Params const &params_in, char *smem_buf) {

        auto params = params_in;
        deep_gemm::fp8_ag::ContextFor<AG, MaxThreadsPerBlock> ag(params.workspace, smem_buf);
        const auto original_input_A = params.mainloop.ptr_A;
        ag.stage(params.mainloop.ptr_A, params.mainloop.ptr_scale_A);
        if constexpr (AG::Dedicated) {
            if (ag.communication_only())
                return;
        }
        if constexpr (AG::StaticNativeShape)
            ag.wait_rows(0, AG::M);
        const auto *native_ce_A = reinterpret_cast<const ElementA *>(ag.data());
        const auto *native_ce_SFA = reinterpret_cast<const ElementScale *>(ag.scales());
        if constexpr (!AG::StaticNativeShape) {
            params.mainloop.ptr_A = native_ce_A;
            params.mainloop.ptr_scale_A = native_ce_SFA;
        }
        using namespace cute;
        using X = Underscore;
        int warp_idx = cutlass::canonical_warp_idx_sync();
        if (TileScheduler::GEMM_TYPE == GemmType::MGroupedMasked) {
            // group is small 8|16, just prefetch one cacheline
            __ppu_prefetch_KSD((void *)(params.scheduler.grouped_layout));
        } else if (TileScheduler::GEMM_TYPE == GemmType::MGroupedNoPad) {
            // each warp prefetch one cacheline
            if (warp_idx < N_PREFETCH_CACHELINE) {
                __ppu_prefetch_KSD((void *)(params.scheduler.grouped_layout + (warp_idx << 5)));
            }
        }

        TileScheduler deep_scheduler{[&] {
            if constexpr (AG::StaticNativeShape) {
                static_assert(TileScheduler::GEMM_TYPE == GemmType::Normal);
                return typename TileScheduler::Params{AG::M, nullptr};
            } else {
                return params.scheduler;
            }
        }()};

        // Preconditions
        CUTE_STATIC_ASSERT(is_static<TileShape>::value);

        // Kernel level shared memory storage
        SharedStorage &shared_storage = *reinterpret_cast<SharedStorage *>(smem_buf);

        // Separate out problem shape for convenience
        // Optionally append 1s until problem shape is rank-4 in case its is only rank-3 (MNK)
        auto problem_shape_MNKL = append<4>(params.problem_shape, Int<1>{});
        auto dimensions = [&] {
            if constexpr (AG::StaticNativeShape)
                return make_tuple(int(AG::M), Int<AG::N>{}, Int<AG::K>{}, int(1));
            else
                return problem_shape_MNKL;
        }();
        auto M = get<0>(dimensions);
        auto N = get<1>(dimensions);
        auto K = get<2>(dimensions);
        auto L = get<3>(dimensions);

        // Preconditions
        static_assert(cute::rank(StrideA{}) == 3,
                      "StrideA must be rank-3: [M, K, L]. If batch mode is not needed, set L stride to Int<0>.");
        static_assert(cute::rank(StrideB{}) == 3,
                      "StrideB must be rank-3: [N, K, L]. If batch mode is not needed, set L stride to Int<0>.");
        static_assert(cute::rank(StrideC{}) == 3,
                      "StrideC must be rank-3: [M, N, L]. If batch mode is not needed, set L stride to Int<0>.");
        static_assert(cute::rank(StrideD{}) == 3,
                      "StrideD must be rank-3: [M, N, L]. If batch mode is not needed, set L stride to Int<0>.");

        // Get the appropriate blocks for this thread block -- potential for thread block locality
        int thread_idx = int(threadIdx.x);
        auto blk_shape = TileShape{}; // (BLK_M,BLK_N,BLK_K)
        auto scale_rows = M;
        if constexpr (AG::BlockwisePacket) {
            scale_rows = AG::BlockwisePacket;
        }
        auto strides = make_stride(make_stride(_0{}, _1{}), make_stride(_0{}, scale_rows));
        uint32_t m_block_idx, n_block_idx;
        unsigned acquired_packets = AG::RankTail ? 1u << AG::Rank : 0u;
        constexpr int Splits = AG::SplitK;
        deep_gemm::fp8_ag::TileTraversal<AG, TileScheduler, decltype(ag)> traversal(deep_scheduler, ag);
#pragma clang loop licm(disable)
        while (traversal.fetch(m_block_idx, n_block_idx)) {
            const int partition = traversal.partition, first_k = traversal.first_k, part_k = traversal.part_k;
            if constexpr (AG::LocalFirst && !AG::RankTail) {
                // Keep the native L2 tile swizzle; rotate its M coordinates to local rows.
                if constexpr ((AG::M / AG::World) % AG::BM == 0) {
                    constexpr int LT = (AG::M / AG::World) / AG::BM;
                    {
                        constexpr int CeWaveRows = AG::ChunkRows;
                        constexpr int RequestedCT = CeWaveRows / AG::BM > 0 ? CeWaveRows / AG::BM : 1;
                        constexpr int CT = LT > 0 ? (RequestedCT < LT ? RequestedCT : LT) : 1;
                        if constexpr (AG::CopyEngine && LT % CT == 0) {
                            if (m_block_idx < LT)
                                m_block_idx += AG::Rank * LT;
                            else {
                                const int u = m_block_idx - LT, chunk = u / ((AG::World - 1) * CT),
                                          within = u % ((AG::World - 1) * CT);
                                m_block_idx =
                                    ((AG::Rank + 1 + within / CT) % AG::World) * LT + chunk * CT + within % CT;
                            }
                        } else {
                            m_block_idx = (m_block_idx + AG::Rank * LT) % ((AG::M + AG::BM - 1) / AG::BM);
                        }
                    }
                } else {
                    // A native BM192 tile can straddle a power-of-two rank boundary.
                    // Rotate to the first fully local tile (or the containing tile when
                    // none fits), preserving a permutation of the complete native grid.
                    constexpr int LM = AG::M / AG::World;
                    constexpr int First = (AG::Rank * LM + AG::BM - 1) / AG::BM;
                    constexpr int End = ((AG::Rank + 1) * LM) / AG::BM;
                    constexpr int Start = End > First ? First : AG::Rank * LM / AG::BM;
                    m_block_idx = (m_block_idx + Start) % ((AG::M + AG::BM - 1) / AG::BM);
                }
            }
            if constexpr (AG::BlockwisePrefetch) {
                ag.begin_tile();
            }
            if constexpr (!AG::ProducerWait && !AG::BlockwisePrefetch && !AG::RankTail) {
                if constexpr (AG::WeightHint) {
                    constexpr int LocalRows = AG::M / AG::World;
                    const int first_row = int(m_block_idx) * AG::BM;
                    if (first_row < AG::Rank * LocalRows ||
                        min(first_row + AG::BM, AG::M) > (AG::Rank + 1) * LocalRows) {
                        // Warm the first weight line for each N slice while A is in flight.
                        const int column = int(n_block_idx) * AG::BN + warp_idx * 16;
                        if (warp_idx * 16 < AG::BN && column < AG::N) {
                            auto *weights = reinterpret_cast<const ElementB *>(params.mainloop.ptr_B);
                            __ppu_prefetch_KSD(const_cast<ElementB *>(weights + int64_t(column) * AG::K));
                        }
                    }
                }
                if constexpr (!AG::StaticNativeShape) {
                    ag.wait_rows(int(m_block_idx) * AG::BM, AG::BM);
                }
            }
            int packet_first_row = 0;
            if constexpr (AG::RankTail) {
                // Keep the native math box and predicate only the final owner tile.
                // Codes and scales share one owner descriptor and one readiness import.
                constexpr int OwnerPacketRows = AG::BlockwisePacket;
                constexpr int OwnerBlockRows = size<0>(TileShape{});
                constexpr int TilesPerRank = (OwnerPacketRows + OwnerBlockRows - 1) / OwnerBlockRows;
                const int packet_rank = (int(m_block_idx) / TilesPerRank + AG::Rank) % AG::World;
                m_block_idx %= TilesPerRank;
                packet_first_row = packet_rank * OwnerPacketRows;
                const unsigned source_bit = 1u << packet_rank;
                if (!(acquired_packets & source_bit)) {
                    ag.wait_rows(packet_first_row, OwnerPacketRows);
                    acquired_packets |= source_bit;
                }
            }
            auto m_coord = m_block_idx;
            auto n_coord = n_block_idx;
            auto l_coord = 0;
            if constexpr (AG::RankTail) {
                M = AG::BlockwisePacket;
            } else {
                M = deep_scheduler.curr_problem_m();
            }
            auto offset_scalea = deep_scheduler.curr_offset_scalea();
            auto scale_offset_b = deep_scheduler.curr_offset_b(m_block_idx);
            const auto offset_a = deep_scheduler.curr_offset_a(get<2>(params.mainloop.dA));
            auto offset_b = deep_scheduler.curr_offset_b(m_block_idx, get<2>(params.mainloop.dB));
            const ElementA *ptr_A = (AG::StaticNativeShape ? native_ce_A : params.mainloop.ptr_A) + offset_a;
            const ElementB *weight_base = reinterpret_cast<const ElementB *>(params.mainloop.ptr_B);
            const ElementScale *scale_base = reinterpret_cast<const ElementScale *>(params.mainloop.ptr_scale_B);
            if constexpr (kUseReplicaWeights) {
                const uint32_t expert = deep_scheduler.curr_group_idx;
                if (expert >= params.num_master_groups) {
                    offset_b = int64_t(expert - params.num_master_groups) * N * K;
                    scale_offset_b = offset_b;
                    weight_base = params.rhs_replicas;
                    scale_base = params.rhs_replica_scales;
                }
            }
            const ElementB *ptr_B = weight_base + offset_b;
            const ElementScale *ptr_scale_A =
                (AG::StaticNativeShape ? native_ce_SFA
                                       : reinterpret_cast<const ElementScale *>(params.mainloop.ptr_scale_A)) +
                offset_scalea;
            // Each expert owns ceil(N/128) * ceil(K/128) scale blocks.
            const auto expert_idx = scale_offset_b / (int64_t(N) * int64_t(K));
            const auto scale_stride_b = int64_t(cute::ceil_div(N, 128)) * cute::ceil_div(K, 128);
            const ElementScale *ptr_scale_B = scale_base + expert_idx * scale_stride_b;
            if constexpr (AG::SplitK) {
                ptr_A += first_k;
                ptr_B += first_k;
                ptr_scale_A += int64_t(first_k / 128) * scale_rows;
                ptr_scale_B += first_k / 128;
            }
            auto mk_layout = make_layout(
                make_shape(make_shape(Int<1>{}, scale_rows), make_shape(Int<128>{}, cute::ceil_div(K, 128))), strides);
            LayoutSFA layout_SFA =
                make_layout(append(shape(mk_layout), L), append(stride(mk_layout), size(filter_zeros(mk_layout))));

            auto blk_coord_mnkl = make_coord(m_coord, n_coord, _, l_coord);
            auto input_blk_coord = blk_coord_mnkl;
            if constexpr (AG::BlockwisePacket) {
                constexpr int PacketRows = AG::BlockwisePacket;
                constexpr int BlockRows = size<0>(TileShape{});
                if constexpr (!AG::RankTail) {
                    static_assert(PacketRows % BlockRows == 0);
                    packet_first_row = int(m_block_idx) / (PacketRows / BlockRows) * PacketRows;
                    get<0>(input_blk_coord) = int(m_block_idx) % (PacketRows / BlockRows);
                }
                const int64_t packet_row_bytes = K + (K / 128) * sizeof(float);
                const auto *packet = static_cast<const char *>(static_cast<const void *>(params.mainloop.ptr_A)) +
                                     int64_t(packet_first_row) * packet_row_bytes;
                ptr_A = reinterpret_cast<const ElementA *>(packet);
                ptr_scale_A = reinterpret_cast<const ElementScale *>(packet + int64_t(PacketRows) * K);
            }
            if constexpr (AG::Enabled && !AG::PacketK && !AG::BlockwisePacket && (AG::CopyEngine)) {
                if constexpr ((AG::M / AG::World) % AG::BM == 0) {
                    const int local_begin = AG::Rank * (AG::M / AG::World);
                    if (int(m_block_idx) * AG::BM >= local_begin &&
                        int(m_block_idx) * AG::BM < local_begin + AG::M / AG::World) {
                        ptr_A = reinterpret_cast<const ElementA *>(original_input_A);
                        ptr_scale_A += local_begin;
                        get<0>(input_blk_coord) -= local_begin / AG::BM;
                    }
                }
            }
            CollectiveMainloop collective_mainloop;
            // update actual global ptr offset
            MainloopParams update_params = [&] {
                if constexpr (AG::StaticNativeShape)
                    return MainloopParams{ptr_A,
                                          make_stride(int64_t(AG::K), Int<1>{}, int64_t(AG::M) * AG::K),
                                          ptr_B,
                                          make_stride(int64_t(AG::K), Int<1>{}, int64_t(AG::N) * AG::K),
                                          4,
                                          ptr_scale_A,
                                          layout_SFA,
                                          ptr_scale_B,
                                          params.mainloop.layout_SFB};
                else
                    return MainloopParams{ptr_A,       params.mainloop.dA, ptr_B,       params.mainloop.dB,        4,
                                          ptr_scale_A, layout_SFA,         ptr_scale_B, params.mainloop.layout_SFB};
            }();
            problem_shape_MNKL = ProblemShape{M, N, K, L};
            auto load_inputs = [&] {
                if constexpr (AG::BlockwisePacket) {
                    return collective_mainloop.load_init(ProblemShape{AG::BlockwisePacket, N, K, L}, input_blk_coord,
                                                         update_params);
                } else if constexpr (AG::SplitK) {
                    return collective_mainloop.load_init(ProblemShape{M, N, part_k, L}, input_blk_coord, update_params);
                } else {
                    return collective_mainloop.load_init(problem_shape_MNKL, input_blk_coord, update_params);
                }
            }();
            static_assert(cute::tuple_size_v<decltype(load_inputs)> >= 2,
                          "Output of load_init must have at least two elements (A, B)");

            Tensor gA = get<0>(load_inputs);
            Tensor gB = get<1>(load_inputs);
            // Compute tile residues for predication
            auto m_max_coord = M - size<0>(gA) * get<0>(blk_coord_mnkl); // M - BLK_M * m_coord
            auto n_max_coord = N - size<0>(gB) * get<1>(blk_coord_mnkl); // N - BLK_N * n_coord
            auto k_residue = K - size<1>(gA) * size<2>(gA);              // K - BLK_K * k_coord_max
            auto residue_mnk = make_tuple(m_max_coord, n_max_coord, k_residue);
            // Allocate the tiled_mma and the accumulators for the (M,N) blk_shape
            TiledMma tiled_mma;
            Tensor accumulators = partition_fragment_C(tiled_mma, take<0, 2>(blk_shape)); // (MMA,MMA_M,MMA_N)
            clear(accumulators);

            auto k_tile_iter = cute::make_coord_iterator(shape<2>(gA));
            int k_tile_count = size<2>(gA);

            // Perform the collective scoped MMA
            if constexpr (AG::BlockwisePrefetch || AG::ProducerWait) {
                collective_mainloop(update_params, load_inputs, accumulators, k_tile_iter, k_tile_count, thread_idx,
                                    smem_buf, ag, int(m_block_idx) * AG::BM);
            } else {
                collective_mainloop(update_params, load_inputs, accumulators, k_tile_iter, k_tile_count, thread_idx,
                                    smem_buf);
            }
            if constexpr (AG::SplitK) {
                deep_gemm::fp8_ag::finish_packet_split<Splits, AG::Quantize>(
                    static_cast<const int64_t *>(params.workspace), partition, m_block_idx, n_block_idx, M, N,
                    tiled_mma, accumulators, take<0, 2>(blk_shape), params.epilogue.ptr_D);
            } else {
                // update params.epilogue for ptrC and ptrD
                auto params_epilogue_local = params.epilogue;
                if constexpr (AG::RankTail) {
                    params_epilogue_local.ptr_D += int64_t(packet_first_row) * N;
                } else {
                    params_epilogue_local.ptr_D += deep_scheduler.curr_offset_c(cute::get<2>(params_epilogue_local.dD));
                }
                // Epilogue and write to gD
                CollectiveEpilogue epilogue{params_epilogue_local, shared_storage.tensors.epilogue};
                epilogue(problem_shape_MNKL, blk_shape, blk_coord_mnkl, accumulators, tiled_mma, residue_mnk,
                         thread_idx, (char *)&shared_storage.tensors.epilogue);
                if constexpr (kEnableSboOverlap && TileScheduler::GEMM_TYPE == GemmType::MGroupedMasked) {
                    cp_async_wait<0>();
                    __syncthreads();

                    if (threadIdx.x == 0) {
                        tix::atomic_add_release_global(
                            params.signal +
                                deep_scheduler.curr_group_idx *
                                    math::ceil_div(deep_scheduler.params.shape_m, TileScheduler::BLOCK_M) +
                                m_block_idx,
                            1);
                    }
                }
            }
        } // Scheduler work fetch loop
        ag.finish();
    }
};

template <class AG, class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_,
          bool kEnableSboOverlap>
class Fp8BlockwiseAGGemm<AG, ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, kEnableSboOverlap,
                         true, false>
    : public DeepGemmUniversal<ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_,
                               kEnableSboOverlap, true, false> {
    using Base = DeepGemmUniversal<ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_,
                                   kEnableSboOverlap, true, false>;

  public:
    //
    // Type Aliases
    //
    using ProblemShape = ProblemShape_;
    static_assert(cute::rank(ProblemShape{}) == 3 or cute::rank(ProblemShape{}) == 4,
                  "ProblemShape{} should be <M,N,K> or <M,N,K,L>");
    // Mainloop derived types
    using CollectiveMainloop = CollectiveMainloop_;
    using TileShape = typename CollectiveMainloop::TileShape;
    using TiledMma = typename CollectiveMainloop::TiledMma;
    using ArchTag = typename CollectiveMainloop::ArchTag;
    using ElementA = typename CollectiveMainloop::ElementA;
    using StrideA = typename CollectiveMainloop::StrideA;
    using ElementB = typename CollectiveMainloop::ElementB;
    using StrideB = typename CollectiveMainloop::StrideB;
    using ElementScale = typename CollectiveMainloop::ElementScale;
    using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
    using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
    using ClusterShape = typename DispatchPolicy::ClusterShape;
    using MainloopArguments = typename CollectiveMainloop::Arguments;
    using MainloopParams = typename CollectiveMainloop::Params;

    // Epilogue derived types
    using CollectiveEpilogue = CollectiveEpilogue_;
    using ElementC = typename CollectiveEpilogue::ElementC;
    using StrideC = typename CollectiveEpilogue::StrideC;
    using ElementD = typename CollectiveEpilogue::ElementD;
    using StrideD = typename CollectiveEpilogue::StrideD;
    using EpilogueArguments = typename CollectiveEpilogue::Arguments;
    using EpilogueParams = typename CollectiveEpilogue::Params;

    using TileScheduler = TileScheduler_;
    using TileSchedulerArguments = typename TileScheduler::Arguments;
    using TileSchedulerParams = typename TileScheduler::Params;
    using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;

    using LayoutSFA = typename CollectiveMainloop::LayoutSFA;
    using LayoutSFB = typename CollectiveMainloop::LayoutSFB;
    static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));

    static constexpr int ScaleGranularityM = CollectiveMainloop::ScaleGranularityM;
    static constexpr int ScaleGranularityN = CollectiveMainloop::ScaleGranularityN;
    static constexpr int ScaleGranularityK = CollectiveMainloop::ScaleGranularityK;
    static constexpr int BlockM = size<0>(TileShape{});
    static constexpr int BlockN = size<1>(TileShape{});
    static constexpr int BlockK = size<2>(TileShape{});

    static constexpr int ScaleMsPerTile = CollectiveMainloop::ScaleMsPerTile;
    static constexpr int ScaleNsPerTile = CollectiveMainloop::ScaleNsPerTile;
    static constexpr int ScaleKsPerTile = CollectiveMainloop::ScaleKsPerTile;

    static constexpr uint32_t MinBlocksPerMultiprocessor =
        ((BlockM == 64) && (BlockN == 128) && (BlockK == 128)) ? 4 : 1;
    static constexpr uint32_t NumMmaWarpGroups = 1;
    static constexpr uint32_t N_PREFETCH_CACHELINE =
        cute::ceil_div(TileScheduler::kNumGroups, 32); // numGroups * sizeof(int) / 128 Byte = cacheline
    static constexpr int N_EXPAND = AG::ColumnExpand;
    static constexpr int Stages = TileScheduler::SHAPE_K < BlockK * DispatchPolicy::Stages
                                      ? TileScheduler::SHAPE_K / BlockK
                                      : DispatchPolicy::Stages;

    using typename Base::SharedStorage;

    static constexpr int SharedStorageSize = sizeof(SharedStorage);

    using typename Base::Arguments;

    using typename Base::Params;

    //
    // Methods
    //

    // Convert to underlying arguments. In this case, a simple copy for the aliased type.

    using Base::to_underlying_arguments;

    using Base::can_implement;

    using Base::get_workspace_size;

    using Base::initialize_workspace;

    // Computes the kernel launch grid shape based on runtime parameters

    using Base::get_grid_shape;

    using Base::get_block_shape;

    CUTLASS_DEVICE
    void operator()(Params const &params_in, char *smem_buf) {

        using namespace cute;
        using X = Underscore;

        auto params = params_in;
        deep_gemm::fp8_ag::ContextFor<AG, MaxThreadsPerBlock> ag(params.workspace, smem_buf);
        if constexpr (AG::Quantize) {
            ag.stage(params.mainloop.ptr_A, params.mainloop.ptr_scale_A);
            params.mainloop.ptr_A = reinterpret_cast<const ElementA *>(ag.data());
            params.mainloop.ptr_scale_A = ag.scales();
        }
        int warp_idx = cutlass::canonical_warp_idx_sync();
        if (TileScheduler::GEMM_TYPE == GemmType::MGroupedMasked) {
            // group is small 8|16, just prefetch one cacheline
            __ppu_prefetch_KSD((void *)(params.scheduler.grouped_layout));
        } else if (TileScheduler::GEMM_TYPE == GemmType::MGroupedNoPad) {
            // each warp prefetch one cacheline
            if (warp_idx < N_PREFETCH_CACHELINE) {
                __ppu_prefetch_KSD((void *)(params.scheduler.grouped_layout + (warp_idx << 5)));
            }
        }

        TileScheduler deep_scheduler{params.scheduler};

        // Preconditions
        CUTE_STATIC_ASSERT(is_static<TileShape>::value);

        // Kernel level shared memory storage
        SharedStorage &shared_storage = *reinterpret_cast<SharedStorage *>(smem_buf);

        // Separate out problem shape for convenience
        // Optionally append 1s until problem shape is rank-4 in case its is only rank-3 (MNK)
        auto N = Int<TileScheduler::SHAPE_N>{};
        auto K = Int<TileScheduler::SHAPE_K>{};
        constexpr int L = 1;

        // Preconditions
        static_assert(cute::rank(StrideA{}) == 3,
                      "StrideA must be rank-3: [M, K, L]. If batch mode is not needed, set L stride to Int<0>.");
        static_assert(cute::rank(StrideB{}) == 3,
                      "StrideB must be rank-3: [N, K, L]. If batch mode is not needed, set L stride to Int<0>.");
        static_assert(cute::rank(StrideC{}) == 3,
                      "StrideC must be rank-3: [M, N, L]. If batch mode is not needed, set L stride to Int<0>.");
        static_assert(cute::rank(StrideD{}) == 3,
                      "StrideD must be rank-3: [M, N, L]. If batch mode is not needed, set L stride to Int<0>.");

        // Get the appropriate blocks for this thread block -- potential for thread block locality
        int thread_idx = int(threadIdx.x);
        auto blk_shape = TileShape{}; // (BLK_M,BLK_N,BLK_K)
        constexpr int PacketRows = AG::BlockwisePacket;
        static_assert(!PacketRows || PacketRows % BlockM == 0);
        const auto scale_stride_rows = PacketRows ? PacketRows : get<0>(params.problem_shape);
        auto strides = make_stride(make_stride(_0{}, _1{}), make_stride(_0{}, scale_stride_rows));

        uint32_t m_block_idx, n_block_idx;
#pragma clang loop licm(disable)
        while (deep_scheduler.fetch_next_work(m_block_idx, n_block_idx)) {
            if constexpr (AG::ColumnReuse) {
                if constexpr (AG::LocalFirst) {
                    constexpr int RankRows = AG::M / AG::World;
                    constexpr int Rows = (AG::M + BlockM - 1) / BlockM;
                    constexpr int FirstLocal = (AG::Rank * RankRows + BlockM - 1) / BlockM;
                    m_block_idx = (m_block_idx + FirstLocal) % Rows;
                }
                ag.wait_rows(int(m_block_idx) * BlockM, BlockM);
            }
            auto m_coord = m_block_idx;
            auto n_coord = n_block_idx * N_EXPAND;
            auto l_coord = 0;
            auto M = deep_scheduler.curr_problem_m();
            auto problem_shape_MNKL = ProblemShape{M, N, K, L};

            auto offset_scalea = deep_scheduler.curr_offset_scalea();
            const auto scale_offset_b = deep_scheduler.curr_offset_b(m_block_idx);
            const auto offset_a = deep_scheduler.curr_offset_a(get<2>(params.mainloop.dA));
            const auto offset_b = deep_scheduler.curr_offset_b(m_block_idx, get<2>(params.mainloop.dB));
            const ElementA *ptr_A = reinterpret_cast<const ElementA *>(params.mainloop.ptr_A) + offset_a;
            const ElementB *ptr_B = reinterpret_cast<const ElementB *>(params.mainloop.ptr_B) + offset_b;
            const ElementScale *ptr_scale_A =
                reinterpret_cast<const ElementScale *>(params.mainloop.ptr_scale_A) + offset_scalea;
            // Each expert owns ceil(N/128) * ceil(K/128) scale blocks.
            const auto expert_idx = scale_offset_b / (int64_t(N) * int64_t(K));
            const auto scale_stride_b = int64_t(cute::ceil_div(N, 128)) * cute::ceil_div(K, 128);
            const ElementScale *ptr_scale_B =
                reinterpret_cast<const ElementScale *>(params.mainloop.ptr_scale_B) + expert_idx * scale_stride_b;
            const auto scale_rows = PacketRows ? PacketRows : M;
            auto mk_layout = make_layout(
                make_shape(make_shape(Int<1>{}, scale_rows), make_shape(Int<128>{}, cute::ceil_div(K, 128))), strides);
            LayoutSFA layout_SFA =
                make_layout(append(shape(mk_layout), L), append(stride(mk_layout), size(filter_zeros(mk_layout))));

            auto blk_coord_mnkl = make_coord(m_coord, n_coord, _, l_coord);
            auto input_coord = blk_coord_mnkl;
            if constexpr (AG::BlockwisePacket) {
                constexpr int TilesPerRank = PacketRows / BlockM;
                const int64_t packet_bytes = int64_t(PacketRows) * (K + (K / 128) * sizeof(float));
                const auto *base = [&] {
                    if constexpr (AG::ColumnReuse)
                        return reinterpret_cast<const char *>(ag.data());
                    else
                        return reinterpret_cast<const char *>(params.mainloop.ptr_A);
                }();
                const auto *packet = base + (m_block_idx / TilesPerRank) * packet_bytes;
                ptr_A = reinterpret_cast<const ElementA *>(packet);
                ptr_scale_A = reinterpret_cast<const ElementScale *>(packet + int64_t(PacketRows) * K);
                get<0>(input_coord) = m_block_idx % TilesPerRank;
            } else if constexpr (AG::ColumnReuse) {
                ptr_A = reinterpret_cast<const ElementA *>(ag.data());
                ptr_scale_A = reinterpret_cast<const ElementScale *>(ag.scales());
                constexpr int RankRows = AG::M / AG::World;
                if constexpr (!AG::Quantize && RankRows % BlockM == 0) {
                    constexpr int LocalBegin = AG::Rank * RankRows;
                    const int first_row = int(m_block_idx) * BlockM;
                    if (first_row >= LocalBegin && first_row < LocalBegin + RankRows) {
                        ptr_A = reinterpret_cast<const ElementA *>(params.mainloop.ptr_A);
                        ptr_scale_A += LocalBegin;
                        get<0>(input_coord) -= LocalBegin / BlockM;
                    }
                }
            }
            const auto input_shape = ProblemShape{PacketRows ? PacketRows : M, N, K, L};
            CollectiveMainloop collective_mainloop;
            // update actual global ptr offset
            MainloopParams update_params = {ptr_A,       params.mainloop.dA, ptr_B,       params.mainloop.dB,        4,
                                            ptr_scale_A, layout_SFA,         ptr_scale_B, params.mainloop.layout_SFB};

            auto load_inputs = collective_mainloop.load_init(input_shape, input_coord, update_params);

            static_assert(cute::tuple_size_v<decltype(load_inputs)> >= 2,
                          "Output of load_init must have at least two elements (A, B)");

            Tensor gA = get<0>(load_inputs);
            Tensor gB = get<1>(load_inputs);

            // Compute tile residues for predication
            auto m_max_coord = M - size<0>(gA) * get<0>(blk_coord_mnkl); // M - BLK_M * m_coord
            auto n_max_coord = N - size<0>(gB) * get<1>(blk_coord_mnkl); // N - BLK_N * n_coord
            auto k_residue = K - size<1>(gA) * size<2>(gA);              // K - BLK_K * k_coord_max
            auto residue_mnk = make_tuple(m_max_coord, n_max_coord, k_residue);

            // Allocate the tiled_mma and the accumulators for the (M,N) blk_shape
            TiledMma tiled_mma;
            Tensor accumulators = partition_fragment_C(tiled_mma, take<0, 2>(blk_shape)); // (MMA,MMA_M,MMA_N)

            int k_tile_iter = 0;
            int k_tile_count = size<2>(gA);

            using FrgTensorC = decltype(accumulators);
            FrgTensorC &accum = accumulators;

            using SmemLayoutA = typename CollectiveMainloop::SmemLayoutA;
            using SmemLayoutB = typename CollectiveMainloop::SmemLayoutB;
            using GmemTiledCopyA = typename CollectiveMainloop::GmemTiledCopyA;
            using GmemTiledCopyB = typename CollectiveMainloop::GmemTiledCopyB;
            using GmemTiledCopySFA = typename CollectiveMainloop::GmemTiledCopySFA;
            using SmemCopyAtomA = typename CollectiveMainloop::SmemCopyAtomA;
            using SmemCopyAtomB = typename CollectiveMainloop::SmemCopyAtomB;
            using TransformA = typename CollectiveMainloop::TransformA;
            using TransformB = typename CollectiveMainloop::TransformB;

            using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;

            GmemTiledCopyA &gmem_tiled_copy_A = collective_mainloop.gmem_tiled_copy_A;
            GmemTiledCopyB &gmem_tiled_copy_B = collective_mainloop.gmem_tiled_copy_B;
            GmemTiledCopySFA &gmem_tiled_copy_SFA = collective_mainloop.gmem_tiled_copy_SFA;

            // Construct shared memory tiles
            MainloopSharedStorage &storage = *reinterpret_cast<MainloopSharedStorage *>(smem_buf);
            Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
            Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)
            // Partition the copying of A and B tiles across the threads
            auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
            auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

            Tensor tAgA = gmem_thr_copy_A.partition_S(gA); // (ACPY,ACPY_M,ACPY_K,k)
            Tensor tAsA = gmem_thr_copy_A.partition_D(sA); // (ACPY,ACPY_M,ACPY_K,PIPE)
            Tensor tBgB = gmem_thr_copy_B.partition_S(gB); // (BCPY,BCPY_N,BCPY_K,k)
            Tensor tBsB = gmem_thr_copy_B.partition_D(sB); // (BCPY,BCPY_N,BCPY_K,PIPE)

            auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
            Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, _0{})); // (MMA,MMA_M,MMA_K)
            Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, _0{})); // (MMA,MMA_N,MMA_K)

            CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum)); // MMA_M
            CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum)); // MMA_N
            CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));  // MMA_K

            auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
            auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
            Tensor tCsA = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA)); // (CPY,CPY_M,CPY_K,PIPE)
            Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);              // (CPY,CPY_M,CPY_K)
            CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));      // CPY_M
            CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));      // CPY_K

            auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
            auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
            Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB)); // (CPY,CPY_N,CPY_K,PIPE)
            Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);              // (CPY,CPY_N,CPY_K)
            CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));      // CPY_N
            CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));      // CPY_K

            using SmemLayoutSFA = typename CollectiveMainloop::SmemLayoutSFA;
            using RealSmemLayoutSFA = typename CollectiveMainloop::RealSmemLayoutSFA;

            Tensor gSFA = get<2>(load_inputs);
            auto sSFA = make_tensor(cute::make_smem_ptr(storage.smem_SFA.data()), RealSmemLayoutSFA{});
            auto gmem_thr_copy_SFA = gmem_tiled_copy_SFA.get_slice(thread_idx);
            Tensor tSFAgSFA = gmem_thr_copy_SFA.partition_S(gSFA);
            Tensor tSFAsSFA = gmem_thr_copy_SFA.partition_D(sSFA);

            Tensor mSFB_nkl =
                make_tensor(make_gmem_ptr(update_params.ptr_scale_B), update_params.layout_SFB); // (scale_n,k,l)
            Tensor gSFB_nkl =
                local_tile(mSFB_nkl, TileShape{}, make_coord(_, _, _), Step<X, _1, _1>{}); // (BLK_N,BLK_K,n,k,l)
            Tensor gSFB = gSFB_nkl(_, _, n_coord, _, l_coord);

            constexpr int K_TILE_COUNT = (K + BlockK - 1) / BlockK;
            auto k_tile_iter_reset = k_tile_iter;

            auto copy_to_tsm = [&](int k_pipe_write, int k_idx, int warp_idx) {
                if (warp_idx == 0) {
                    copy(gmem_tiled_copy_A, tAgA(_, _, _, k_idx), tAsA(_, _, _, k_pipe_write));
                } else if (warp_idx == 1) {
                    copy(gmem_tiled_copy_B, tBgB(_, _, _, k_idx), tBsB(_, _, _, k_pipe_write));
                } else if (warp_idx == 2) {
                    copy(gmem_tiled_copy_SFA, tSFAgSFA(_, _, _, k_idx), tSFAsSFA(_, _, _, k_pipe_write));
                }
            };

            // Prologue, Start async loads for all pipes but the last
            CUTLASS_PRAGMA_UNROLL
            for (int k_pipe = 0; k_pipe < Stages; ++k_pipe) {
                if (k_tile_count > 0) {
                    copy_to_tsm(k_pipe, k_tile_iter, warp_idx);
                    ++k_tile_iter;
                }
                cp_async_fence();
                --k_tile_count;
            }
            auto k_tile_count_reset = k_tile_count;

            // Block scaling layout
            auto layout_sSFA_copy =
                make_layout(make_shape(shape<0>(SmemLayoutSFA{}), get<1>(TileShape{}),
                                       make_shape(shape<1>(SmemLayoutSFA{}), shape<2>(SmemLayoutSFA{}))),
                            make_stride(stride<0>(SmemLayoutSFA{}), _0{},
                                        make_stride(stride<1>(SmemLayoutSFA{}), stride<2>(SmemLayoutSFA{}))));

            auto layout_gSFB_copy =
                make_layout(make_shape(get<0>(TileShape{}), shape<0>(gSFB), make_shape(shape<1>(gSFB), shape<2>(gSFB))),
                            make_stride(_0{}, stride<0>(gSFB), make_stride(stride<1>(gSFB), stride<2>(gSFB))));

            Tensor sSFA_copy = make_tensor(cute::make_smem_ptr(storage.smem_SFA.data()), layout_sSFA_copy);
            Tensor gSFB_copy = make_tensor(cute::make_gmem_ptr(gSFB.data()), layout_gSFB_copy);

            Tensor tCsSFA = tiled_mma.get_slice(thread_idx).partition_C(sSFA_copy);
            Tensor tCgSFB = tiled_mma.get_slice(thread_idx).partition_C(gSFB_copy);

            Tensor tCrSFA = make_fragment_like<ElementScale>(tCsSFA(_, _, _, _0{}));
            Tensor tCrSFB = make_fragment_like<ElementScale>(tCgSFB(_, _, _, _0{}));

            __ppu_prefetch_KSD((void *)(raw_pointer_cast(tCgSFB.data())));

            using EngineAccum = typename FrgTensorC::engine_type;
            using LayoutAccum = typename FrgTensorC::layout_type;
            cutlass::gemm::collective::MixAccumulation<EngineAccum, LayoutAccum, ElementAccumulator> accumulation(
                accum, CollectiveMainloop::ScalePromotionInterval, size<2>(tCrA));
            // Current pipe index in smem to read from
            int smem_pipe_read = 0;
            // Current pipe index in smem to write to
            int smem_pipe_write = 0;

            Tensor tCsA_p = tCsA(_, _, _, smem_pipe_read);
            Tensor tCsB_p = tCsB(_, _, _, smem_pipe_read);

            // Size of the register pipeline
            auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
            auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);

            // PREFETCH register pipeline
            if (K_BLOCK_MAX > 1) {
                // Wait until our first prefetched tile is loaded in
                cp_async_wait<Stages - 1>();
                __syncthreads();

                // Prefetch the first rmem from the first k-tile
                copy(smem_tiled_copy_A, tCsA_p(_, _, _0{}), tCrA_copy_view(_, _, _0{}));
                copy(smem_tiled_copy_B, tCsB_p(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
                copy(tCsSFA(_, _, _, make_coord(_0{}, _0{})), tCrSFA);
            }
            for (int n_iter = 0; n_iter < N_EXPAND; n_iter++) {
                clear(accumulators);
                auto blk_coord_mnkl = make_coord(m_coord, n_coord + n_iter, _, l_coord);
                Tensor gSFB = gSFB_nkl(_, _, n_coord + n_iter, _, l_coord);
                Tensor gSFB_copy = make_tensor(cute::make_gmem_ptr(gSFB.data()), layout_gSFB_copy);
                Tensor tCgSFB = tiled_mma.get_slice(thread_idx).partition_C(gSFB_copy);
                int k_iter = 0;
                CUTLASS_PRAGMA_NO_UNROLL
                while (k_tile_count > -(Stages)) {
                    copy(tCgSFB(_, _, _, k_iter * BlockK), tCrSFB);
                    ++k_iter;
                    clear(accumulation());
                    if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile == 1) {
                        tCrSFA(_0{}) = tCrSFA(_0{}) * tCrSFB(_0{});
                    }
                    if constexpr (ScaleMsPerTile > 1 && ScaleNsPerTile == 1) {
                        ElementScale scale_b = tCrSFB(_0{});
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < size(filter_zeros(tCrSFA)); i++) {
                            filter_zeros(tCrSFA)(i) = filter_zeros(tCrSFA)(i) * scale_b;
                        }
                    }
                    if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile > 1) {
                        ElementScale scale_a = tCrSFA(_0{});
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < size(filter_zeros(tCrSFB)); i++) {
                            filter_zeros(tCrSFB)(i) = filter_zeros(tCrSFB)(i) * scale_a;
                        }
                    }
                    // Pipeline the outer products with a static for loop.
                    //
                    // Note, the for_each() function is required here to ensure `k_block` is of type Int<x>.
                    for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
                        if (k_block == K_BLOCK_MAX - 1) {
                            // Slice the smem_pipe_read smem
                            tCsA_p = tCsA(_, _, _, smem_pipe_read);
                            tCsB_p = tCsB(_, _, _, smem_pipe_read);
                        }
                        // Load A, B shmem->regs for k_block+1
                        auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX; // static
                        copy(smem_tiled_copy_A, tCsA_p(_, _, k_block_next), tCrA_copy_view(_, _, k_block_next));
                        copy(smem_tiled_copy_B, tCsB_p(_, _, k_block_next), tCrB_copy_view(_, _, k_block_next));

                        CUTLASS_PRAGMA_UNROLL
                        for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
                            auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
                            // Transform before compute
                            cute::transform(tCrA(_, _, atom_idx), TransformA{});
                            cute::transform(tCrB(_, _, atom_idx), TransformB{});
                            // gemm for one tiled_mma atom on K
                            cute::gemm(tiled_mma, tCrA(_, _, atom_idx), tCrB(_, _, atom_idx), accumulation());
                        }

                        if (k_block == K_BLOCK_MAX - 2) {
                            // Commit the smem for smem_pipe_read
                            if constexpr (Stages > 1) {
                                cp_async_wait<Stages - 2>();
                            } else {
                                cp_async_wait<Stages - 1>();
                            }
                            __syncthreads();
                            if (k_tile_count > 0 || n_iter < N_EXPAND - 1) {
                                if (k_tile_iter >= K_TILE_COUNT) {
                                    if (n_iter < N_EXPAND - 1) {
                                        // load for next n_iter, avoid invalid page
                                        tBgB.data() = tBgB.data() + K * BlockN;
                                    }
                                    k_tile_iter = k_tile_iter_reset;
                                }
                                copy_to_tsm(smem_pipe_write, k_tile_iter, warp_idx);
                            }
                            cp_async_fence();
                            --k_tile_count;
                            ++k_tile_iter;
                            // Advance the pipe -- Doing it here accounts for K_BLOCK_MAX = 1 (no rmem pipe)
                            ++smem_pipe_read;
                            smem_pipe_read = (smem_pipe_read == Stages) ? 0 : smem_pipe_read;
                            smem_pipe_write = smem_pipe_read;
                        }
                    }); // for_each
                    // Block scale the accumulators with reg tensor `tCrSFA` and `tCrSFB`
                    if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile == 1) {
                        ElementScale scale_ab = tCrSFA(_0{});
                        accumulation.scale(scale_ab);
                    }
                    if constexpr (ScaleMsPerTile > 1 && ScaleNsPerTile == 1) {
                        accumulation.scale(tCrSFA);
                    }
                    if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile > 1) {
                        accumulation.scale(tCrSFB);
                    }
                    if constexpr (ScaleMsPerTile > 1 && ScaleNsPerTile > 1) {
                        accumulation.scale(tCrSFA, tCrSFB);
                    }
                    copy(tCsSFA(_, _, _, make_coord(_0{}, smem_pipe_read)), tCrSFA);
                } // while k_tile_count
                  // update params.epilogue for ptrC and ptrD
                auto params_epilogue_local = params.epilogue;
                params_epilogue_local.ptr_C += deep_scheduler.curr_offset_c(cute::get<2>(params_epilogue_local.dC));
                params_epilogue_local.ptr_D += deep_scheduler.curr_offset_c(cute::get<2>(params_epilogue_local.dD));
                // Epilogue and write to gD
                CollectiveEpilogue epilogue{params_epilogue_local, shared_storage.tensors.epilogue};
                epilogue(problem_shape_MNKL, blk_shape, blk_coord_mnkl, accumulators, tiled_mma, residue_mnk,
                         thread_idx, (char *)&shared_storage.tensors.epilogue);
                if (n_iter < N_EXPAND - 1) {
                    k_tile_count = k_tile_count_reset;
                    cp_async_wait<Stages - 1>();
                    __syncthreads();
                    // Prefetch the first rmem from the first k-tile
                    copy(smem_tiled_copy_A, tCsA_p(_, _, Int<0>{}), tCrA_copy_view(_, _, Int<0>{}));
                    copy(smem_tiled_copy_B, tCsB_p(_, _, Int<0>{}), tCrB_copy_view(_, _, Int<0>{}));
                }
            } // for n_iter

            if constexpr (kEnableSboOverlap && TileScheduler::GEMM_TYPE == GemmType::MGroupedMasked) {
                cp_async_wait<0>();
                __syncthreads();

                if (threadIdx.x == 0) {
                    tix::atomic_add_release_global(
                        params.signal +
                            deep_scheduler.curr_group_idx *
                                math::ceil_div(deep_scheduler.params.shape_m, TileScheduler::BLOCK_M) +
                            m_block_idx,
                        1);
                }
            }
        } // Scheduler work fetch loop
    }
};

} // namespace deep_gemm::gemm_comm

#pragma clang diagnostic pop
