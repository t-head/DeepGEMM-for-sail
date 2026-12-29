/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once
#if __has_include(<sail/cooperative_groups.h>)
#include <sail/cooperative_groups.h>
namespace deep_gemm { namespace segment_groups = ::sail::cooperative_groups; }
#else
#include <cooperative_groups.h>
namespace deep_gemm { namespace segment_groups = ::cooperative_groups; }
#endif

namespace deep_gemm::dense_fused {

// Each CU handles one tile in every complete wave. For the last, partial
// wave, several CTAs each compute a disjoint span of whole K128 groups.
// The CTA with span zero combines the FP32 fragments before the only cast.
template <class Kernel, int N, int K>
struct SegmentedTail : Kernel {
    using Tile = typename Kernel::TileShape;
    using Mainloop = typename Kernel::CollectiveMainloop;
    using Epilogue = typename Kernel::CollectiveEpilogue;
    using Mma = typename Kernel::TiledMma;
    static constexpr int Rows = cute::size<0>(Tile{});
    static constexpr int Columns = cute::size<1>(Tile{});
    static constexpr int Groups = K / 128;
    static constexpr int Threads = Kernel::MaxThreadsPerBlock;
    static constexpr int PerThread = Rows * Columns / Threads;
    static_assert(PerThread % 4 == 0 && cute::size<2>(Tile{}) == 128);

    CUTLASS_DEVICE void operator()(const typename Kernel::Params& p, char* smem) {
        using namespace cute;
        const int rank = blockIdx.x;
        const int tid = threadIdx.x;
        const int cus = gridDim.x;
        const int m = get<0>(p.problem_shape);
        constexpr int panel_count = (N + Columns - 1) / Columns;
        const int row_count = (m + Rows - 1) / Rows;
        const int tiles = row_count * panel_count;
        const int waves = tiles / cus;
        const int tail = tiles - waves * cus;
        const int pieces = min(6, min(Groups / 4, cus / tail));
        const int part = rank / tail;
        const int slot = rank % tail;
        auto& storage = reinterpret_cast<typename Kernel::SharedStorage*>(smem)->tensors;
        typename Kernel::TileScheduler scheduler{p.scheduler};
        Mma mma;
        const Tile tile{};
        #pragma clang loop unroll(disable)
        for (int wave = 0; wave <= waves; ++wave) {
            const bool partial = wave == waves;
            const bool active = !partial || part < pieces;
            const int index = wave * cus + (partial ? slot : rank);
            uint32_t im, in;
            scheduler.get_swizzled_block_idx(row_count, index, im, in);
            const auto block = make_coord(im, in, _, 0);
            auto acc = partition_fragment_C(mma, take<0,2>(tile));
            clear(acc);
            if (active) {
                Mainloop loop;
                auto in_tiles = loop.load_init(p.problem_shape, block, p.mainloop);
                int first = partial ? Groups * part / pieces : 0;
                int end = partial ? Groups * (part + 1) / pieces : Groups;
                loop(p.mainloop, in_tiles, acc, counting_iterator<int>{first}, end - first, tid, smem);
            }
            if (partial) {
                auto scratch = static_cast<float4*>(p.workspace);
                constexpr int vecs = PerThread / 4;
                constexpr int stride = Threads * vecs;
                if (active && part != 0) {
                    #pragma unroll
                    for (int v = 0; v < vecs; ++v) {
                        scratch[(rank - tail) * stride + v * Threads + tid] =
                            make_float4(acc(4*v), acc(4*v+1), acc(4*v+2), acc(4*v+3));
                    }
                }
                segment_groups::this_grid().sync();
                if (part != 0) return;
                #pragma clang loop unroll(disable)
                for (int other = 0; other < pieces-1; ++other) {
                    #pragma unroll
                    for (int v = 0; v < vecs; ++v) {
                        const float4 x = scratch[(other*tail+slot)*stride + v*Threads + tid];
                        acc(4*v) += x.x;
                        acc(4*v+1) += x.y;
                        acc(4*v+2) += x.z;
                        acc(4*v+3) += x.w;
                    }
                }
            }
            auto residue = make_tuple(m - Rows * int(im), N - Columns * int(in), 0);
            Epilogue epilogue{p.epilogue, storage.epilogue};
            epilogue(p.problem_shape, tile, block, acc, mma, residue, tid, smem);
        }
    }
};
} // namespace deep_gemm::dense_fused
