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
#include <deep_gemm/impls/ppu0015_fp8_gemm.cuh>
#include <cutlass/gemm/collective/ppu_mma_aiu_multistage_with_scale.hpp>
#include <cute/numeric/numeric_types.hpp>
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

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

namespace cutlass::gemm::collective {

struct Fp8BlockwisePolicy {
    static constexpr bool CustomScaleCopy = false, PrefetchAllB = false;
    static __device__ __forceinline__ void sync() { __syncthreads(); }
    template <class Ready>
    static __device__ __forceinline__ void wait(const Ready&, int, int, bool) {}
};

template <class Policy, typename Arch, int Stages_, class TileShape_, class ElementA_, class StridePairA_,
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
            if constexpr (Policy::CustomScaleCopy) {
                static_assert(ScaleGranularityM == 1);
                return Policy::template scale_tile<ScaleMsPerTile>(params.ptr_scale_A, int(m_coord), int(M));
            } else {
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
                               make_coord(m_coord / m_factor, _));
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

        if constexpr (Policy::CustomScaleCopy) {
            return cute::make_tuple(gA, gB, get<0>(scale_a), gSFB, get<1>(scale_a));
        } else {
            return cute::make_tuple(gA, gB, get<0>(scale_a), gSFB);
        }
    }

    template <class... Ts, class FrgTensorC, class KTileIterator,
              class Readiness = cute::tuple<>>
    CUTLASS_DEVICE void operator()(Params const &mainloop_params, cute::tuple<Ts...> const &load_inputs,
                                   FrgTensorC &accum, KTileIterator k_tile_iter, int k_tile_count, int thread_idx,
                                   char *smem_buf, Readiness const &ready = {}, int row0 = 0) {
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
                Policy::wait(ready, row0, k_idx, false);
                copy(gmem_tiled_copy_A, tAgA(_, _, _, k_idx), tAsA(_, _, _, k_pipe_write));
            } else if constexpr (ProducerWarpIdx == 3 && SeparateWeightProducer) {
                copy(gmem_tiled_copy_B, tBgB(_, _, _, k_idx), tBsB(_, _, _, k_pipe_write));
            } else if constexpr (ProducerWarpIdx == 1 || ProducerWarpIdx == 2) {
                if constexpr (ProducerWarpIdx == 1)
                    copy(gmem_tiled_copy_SFB, tSFBgSFB(_, _, _, k_idx), tSFBsSFB(_, _, _, k_pipe_write));
                // A two-warp CTA combines the two scale producers on its second warp.
                if constexpr (ProducerWarpIdx == 2 || (ProducerWarpIdx == 1 && NumThreadsPerCTA == 64)) {
                    Policy::wait(ready, row0, k_idx, true);
                    if constexpr (Policy::CustomScaleCopy) {
                        Policy::template copy_scales<ScaleMsPerTile, ScaleKsPerTile>(
                            get<2>(load_inputs), get<4>(load_inputs), sSFA, thread_idx % 32, k_idx, k_pipe_write);
                    } else {
                        auto gmem_thr_copy_SFA = gmem_tiled_copy_SFA.get_slice(thread_idx);
                        Tensor tSFAgSFA = gmem_thr_copy_SFA.partition_S(get<2>(load_inputs));
                        Tensor tSFAsSFA = gmem_thr_copy_SFA.partition_D(sSFA);
                        copy(gmem_tiled_copy_SFA, tSFAgSFA(_, _, _, k_idx), tSFAsSFA(_, _, _, k_pipe_write));
                    }
                }
            }
        };

        if constexpr (Policy::PrefetchAllB) {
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
                    copy_to_tsm(Int<0>{}, k_pipe, *k_tile_iter, Int<Policy::PrefetchAllB>{});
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
            Policy::sync();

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
                            Policy::sync();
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
        Policy::sync();
    }
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <class Native, class Policy = Fp8BlockwisePolicy>
struct RebindFp8SlabMma;
template <class Policy, typename Arch, int Stages_, class TileShape_, class ElementA_, class StridePairA_,
          class ElementB_, class StridePairB_, class TiledMma_, class GmemTiledCopyPairA_, class SmemLayoutAtomPairA_,
          class SmemCopyAtomA_, class TransformA_, class GmemTiledCopyPairB_, class SmemLayoutAtomPairB_,
          class SmemCopyAtomB_, class TransformB_>
struct RebindFp8SlabMma<
    CollectiveMma<Arch, MainloopWithScalePPUAiu<Stages_, KernelAiuMultistageWithBlockWiseScale>, TileShape_, ElementA_,
                  StridePairA_, ElementB_, StridePairB_, TiledMma_, GmemTiledCopyPairA_, SmemLayoutAtomPairA_,
                  SmemCopyAtomA_, TransformA_, GmemTiledCopyPairB_, SmemLayoutAtomPairB_, SmemCopyAtomB_, TransformB_>,
    Policy> {
    using type = Fp8SlabMma<Policy, Arch, Stages_, TileShape_, ElementA_, StridePairA_, ElementB_, StridePairB_,
                            TiledMma_, GmemTiledCopyPairA_, SmemLayoutAtomPairA_, SmemCopyAtomA_, TransformA_,
                            GmemTiledCopyPairB_, SmemLayoutAtomPairB_, SmemCopyAtomB_, TransformB_>;
};

} // namespace cutlass::gemm::collective

#pragma clang diagnostic pop
