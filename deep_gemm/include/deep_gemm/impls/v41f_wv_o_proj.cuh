#pragma once

#include <deep_gemm/common/api_builtin.cuh>
#if !DG_PPU_USE_LEGACY_SDK_API
#include <sail/cooperative_groups.h>
#else
#include <cooperative_groups.h>
namespace sail { namespace cooperative_groups = ::cooperative_groups; }
#endif
#include <deep_gemm/impls/v41f_wv_o_tile.cuh>
#include <deep_gemm/scheduler/densegemm_scheduler_cutlass3.cuh>

namespace deep_gemm::v41f_projection {

constexpr int kGroups = 8;
constexpr int kInputRank = 4096;
constexpr int kGroupRank = 1024;
constexpr int kMidRank = kGroups * kGroupRank;
constexpr int kHidden = 5120;

template <int TileN = 64>
CUTLASS_DEVICE int swizzle_small_o_column(int column) {
    constexpr int kColumnTiles = kHidden / TileN;
    constexpr int kInterleave = 4;
    return column % kInterleave * (kColumnTiles / kInterleave) + column / kInterleave;
}

// A and D can have an extra group dimension interleaved between consecutive rows.
template <class Config, int BlockM, int BlockN, int K, int N, int ARow, int DRow, bool Grouped>
CUTLASS_DEVICE void gemm_tile(int m, int tile_m, int tile_n,
        const cutlass::float_e4m3_t* a, const float* sa,
        const cutlass::float_e4m3_t* b, const float* sb,
        cutlass::bfloat16_t* d, char* smem) {
    using Pipeline = ProjectionPipeline<Config, K, N, ARow, DRow, Grouped ? kGroups : 1>;
    const typename Pipeline::Tile tile{a, b, sa, sb, d, tile_m * BlockM, tile_n * BlockN};
    Pipeline pipeline(m, smem);
    const auto operands = pipeline.operands(tile, m);
    auto accum = pipeline.multiply(operands, tile, m, 0);
    cute::cp_async_wait<0>();
    Config::barrier();
    pipeline.store(accum, tile, m, Pipeline::scale_stage(0));
}

CUTLASS_DEVICE float bf16_code_to_float(uint32_t bits) {
    return __uint_as_float((bits & 0xffffu) << 16);
}

// Quantize several independent rows per CTA while sharing the block barriers.
template <int Threads, int RowThreads, bool PackedAmax = false>
CUTLASS_DEVICE void quantize_rows(int first_row, int m, const cutlass::bfloat16_t* bf16,
        cutlass::float_e4m3_t* fp8, float* scales, char* smem) {
    constexpr int kPacks = kMidRank / 8;
    constexpr int kWarpsPerRow = RowThreads / 32;
    static_assert(RowThreads % 32 == 0 && Threads % RowThreads == 0 && kPacks % RowThreads == 0);
    const int tid = threadIdx.x;
    const int row = first_row + tid / RowThreads;
    const int row_tid = tid % RowThreads;
    const int lane = row_tid % 32;
    auto* warp_max = reinterpret_cast<float*>(smem);
    auto* row_max = warp_max + (tid / RowThreads) * kWarpsPerRow;
    float max_abs = 0;
    uint32_t packed_max = 0;
    uint4 packs[kPacks / RowThreads];
    if (row < m) {
        const auto* input = reinterpret_cast<const uint4*>(bf16 + int64_t(row) * kMidRank);
        #pragma unroll
        for (int i = 0; i < kPacks / RowThreads; ++i) {
            const uint4 data = input[row_tid + i * RowThreads];
            packs[i] = data;
            const uint32_t words[] = {data.x, data.y, data.z, data.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (PackedAmax) {
                    packed_max = __vmaxu2(packed_max, words[j] & 0x7fff7fffu);
                } else {
                    max_abs = fmaxf(max_abs, fabsf(bf16_code_to_float(words[j])));
                    max_abs = fmaxf(max_abs, fabsf(bf16_code_to_float(words[j] >> 16)));
                }
            }
        }
    }
    if constexpr (PackedAmax) {
        // Unsigned BF16 magnitudes order finite values. Use fmaxf for a lane containing NaNs.
        const uint32_t max_bits = max(packed_max & 0x7fffu, packed_max >> 16);
        if (max_bits <= 0x7f80u) {
            max_abs = bf16_code_to_float(max_bits);
        } else {
            for (int i = 0; i < kPacks / RowThreads; ++i) {
                const uint4 data = packs[i];
                const uint32_t words[] = {data.x, data.y, data.z, data.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    max_abs = fmaxf(max_abs, fabsf(bf16_code_to_float(words[j])));
                    max_abs = fmaxf(max_abs, fabsf(bf16_code_to_float(words[j] >> 16)));
                }
            }
        }
    }
    max_abs = epilogue::quant::warp_amax(max_abs);
    float inverse;
    if constexpr (RowThreads == 32) {
        float local_inverse = 0.0f;
        if (lane == 0) {
            const float amax = fmaxf(max_abs, 1e-10f);
            if (row < m)
                scales[row] = amax * (1.0f / 448.0f);
            local_inverse = __fdividef(448.0f, amax);
        }
        inverse = __shfl_sync(0xffffffffu, local_inverse, 0);
    } else {
        if (lane == 0)
            row_max[row_tid / 32] = max_abs;
        __syncthreads();
        if (row_tid < 32) {
            const float amax = fmaxf(epilogue::quant::warp_amax(lane < kWarpsPerRow ? row_max[lane] : 0.0f), 1e-10f);
            if (lane == 0) {
                if (row < m)
                    scales[row] = amax * (1.0f / 448.0f);
                row_max[0] = __fdividef(448.0f, amax);
            }
        }
        __syncthreads();

        inverse = row_max[0];
    }

    if (row < m) {
        const float inv = inverse;
        auto* codes = reinterpret_cast<uint2*>(fp8 + int64_t(row) * kMidRank);
        #pragma unroll
        for (int i = 0; i < kPacks / RowThreads; ++i) {
            const uint4 data = packs[i];
            const uint32_t words[] = {data.x, data.y, data.z, data.w};
            uint16_t encoded[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                encoded[j] = epilogue::quant::fp8_pair(
                    bf16_code_to_float(words[j]) * inv, bf16_code_to_float(words[j] >> 16) * inv);
            codes[row_tid + i * RowThreads] = make_uint2(
                uint32_t(encoded[0]) | (uint32_t(encoded[1]) << 16),
                uint32_t(encoded[2]) | (uint32_t(encoded[3]) << 16));
        }
    }
    if constexpr (RowThreads != 32)
        __syncthreads();
}

// Stage the next tile while the current tile is being dequantized and stored.
template <class Config, int BlockM, int BlockN, int K, int N, int ARow, int DRow, int Groups,
          class TileCoords>
CUTLASS_DEVICE void project_prefetched_tiles(int m, int num_tiles, TileCoords coords,
        const cutlass::float_e4m3_t* a, const float* sa,
        const cutlass::float_e4m3_t* b, const float* sb,
        cutlass::bfloat16_t* d, char* smem, int first_task = -1) {
    using Pipeline = ProjectionPipeline<Config, K, N, ARow, DRow, Groups>;
    using Tile = typename Pipeline::Tile;
    int task = first_task < 0 ? int(blockIdx.x) : first_task;
    if (task >= num_tiles)
        return;
    const auto get_tile = [&](int index) {
        int group;
        uint32_t row, col;
        coords(index, group, row, col);
        return Tile{a + group * K, b + group * N * K, sa + group, sb + group * N,
                    d + group * N, int(row) * BlockM, int(col) * BlockN};
    };
    Pipeline pipeline(m, smem);
    int stage = 0;
    Tile tile = get_tile(task);
    pipeline.prefill(pipeline.operands(tile, m), stage);
    for (; task < num_tiles; task += gridDim.x) {
        const auto accum = pipeline.multiply(pipeline.operands(tile, m), tile, m, stage);
        const int scale_stage = Pipeline::scale_stage(stage);
        const Tile output = tile;
        const bool has_next = task + gridDim.x < num_tiles;
        if (has_next) {
            tile = get_tile(task + gridDim.x);
            // The next tile fills all stages except the one holding the current scales.
            stage = (scale_stage + 1) % Config::Stages;
            pipeline.prefill(pipeline.operands(tile, m), stage);
            cute::cp_async_wait<Config::Stages - 1>();
        } else {
            cute::cp_async_wait<0>();
        }
        Config::barrier();
        pipeline.store(accum, output, m, scale_stage);
    }
}

// Use a smaller M tile for the last rows after prefetching the full tiles.
template <class Overlap, class Fringe, int M, int F, int N, int K, int TotalN,
          int ARow, int DRow, int Groups, int GroupRows>
CUTLASS_DEVICE void project_with_row_fringe(int m,
        const cutlass::float_e4m3_t* a, const float* sa,
        const cutlass::float_e4m3_t* b, const float* sb,
        cutlass::bfloat16_t* d, char* smem) {
    constexpr int n_tiles = TotalN / N;
    static_assert(TotalN % N == 0);
    const int full_rows = m / M * M;
    const int full_m_tiles = full_rows / M;
    const int tiles_per_group = full_m_tiles * n_tiles;
    const int full_tiles = tiles_per_group * Groups;
    const DenseGemmTileSchedulerParams params(full_rows, TotalN, K);
    DenseGemmScheduler<M, N, GroupRows> scheduler(params);
    auto coords = [&](int task, int& group, uint32_t& mi, uint32_t& ni) {
        group = task / tiles_per_group;
        scheduler.get_swizzled_block_idx(full_m_tiles, task - group * tiles_per_group, mi, ni);
    };
    project_prefetched_tiles<Overlap, M, N, K, TotalN, ARow, DRow, Groups>(
        full_rows, full_tiles, coords, a, sa, b, sb, d, smem);

    const int remaining_rows = m - full_rows;
    const int fringe_m_tiles = (remaining_rows + F - 1) / F;
    const int fringe_per_group = fringe_m_tiles * n_tiles;
    const int ctas = gridDim.x;
    // Continue the same round-robin assignment into the smaller fringe tiles.
    const int first = (int(blockIdx.x) + ctas - full_tiles % ctas) % ctas;
    for (int task = first; task < fringe_per_group * Groups; task += ctas) {
        const int group = task / fringe_per_group;
        const int group_tile = task - group * fringe_per_group;
        gemm_tile<Fringe, F, N, K, TotalN, ARow, DRow, (Groups > 1)>(
            remaining_rows, group_tile / n_tiles, group_tile % n_tiles,
            a + int64_t(full_rows) * ARow + group * K, sa + int64_t(full_rows) * Groups + group,
            b + int64_t(group) * TotalN * K, sb + group * TotalN,
            d + int64_t(full_rows) * DRow + group * TotalN, smem);
    }
}

// Each 39-CTA wave covers every O column for one row tile.
template <class Narrow, class Wide, int M, int WideN, bool Scatter>
CUTLASS_DEVICE void project_balanced_o(int m,
        const cutlass::float_e4m3_t* a, const float* sa,
        const cutlass::float_e4m3_t* b, const float* sb,
        cutlass::bfloat16_t* out, char* smem) {
    constexpr int kNarrow = 128;
    constexpr int kTiles = 39;
    constexpr int kWideTiles = (kHidden - kTiles * kNarrow) / (WideN - kNarrow);
    constexpr int kWideStride = (kTiles - 1) / kWideTiles;
    static_assert(kWideTiles * WideN + (kTiles - kWideTiles) * kNarrow == kHidden);
    const int rows = (m + M - 1) / M;
    for (int task = blockIdx.x; task < rows * kTiles; task += gridDim.x) {
        const int row = task / kTiles;
        const int tile = task % kTiles;
        const int wide_before = Scatter ? min(kWideTiles, (tile + kWideStride - 1) / kWideStride)
                                        : min(kWideTiles, tile);
        const int channel = tile * kNarrow + wide_before * (WideN - kNarrow);
        const auto* weight = b + int64_t(channel) * kMidRank;
        const bool wide = Scatter ? tile % kWideStride == 0 && tile / kWideStride < kWideTiles
                                  : tile < kWideTiles;
        if (wide) {
            gemm_tile<Wide, M, WideN, kMidRank, WideN, kMidRank, kHidden, false>(
                m, row, 0, a, sa, weight, sb + channel, out + channel, smem);
        } else {
            gemm_tile<Narrow, M, kNarrow, kMidRank, kNarrow, kMidRank, kHidden, false>(
                m, row, 0, a, sa, weight, sb + channel, out + channel, smem);
        }
    }
}

// Two column widths balance the number of O tiles in the final wave.
template <class First, class Second, int GroupRows, int FirstTiles>
CUTLASS_DEVICE void project_o_column_groups(int m,
        const cutlass::float_e4m3_t* a, const float* sa,
        const cutlass::float_e4m3_t* b, const float* sb,
        cutlass::bfloat16_t* out, char* smem) {
    constexpr int M = First::M;
    constexpr int FirstTileN = First::N;
    constexpr int SecondTileN = Second::N;
    constexpr int FirstN = FirstTileN * FirstTiles;
    constexpr int SecondN = kHidden - FirstN;
    static_assert(SecondN > 0 && SecondN % SecondTileN == 0);
    static_assert(M == Second::M);

    const DenseGemmTileSchedulerParams p1(m, FirstN, kMidRank), p2(m, SecondN, kMidRank);
    DenseGemmScheduler<M, FirstTileN, GroupRows> s1(p1);
    DenseGemmScheduler<M, SecondTileN, GroupRows> s2(p2);
    auto first = [&](int task, int& group, uint32_t& row, uint32_t& col) {
        group = 0;
        s1.get_swizzled_block_idx(s1.num_aligned_m_blocks, task, row, col);
    };
    auto second = [&](int task, int& group, uint32_t& row, uint32_t& col) {
        group = 0;
        s2.get_swizzled_block_idx(s2.num_aligned_m_blocks, task, row, col);
    };
    project_prefetched_tiles<First, M, FirstTileN, kMidRank, FirstN, kMidRank, kHidden, 1>(
        m, s1.num_blocks, first, a, sa, b, sb, out, smem);
    // Continue round-robin scheduling so the two partial waves use different CTAs.
    const int ctas = gridDim.x;
    const int start = (int(blockIdx.x) + ctas - s1.num_blocks % ctas) % ctas;
    project_prefetched_tiles<Second, M, SecondTileN, kMidRank, SecondN, kMidRank, kHidden, 1>(
        m, s2.num_blocks, second, a, sa, b + int64_t(FirstN) * kMidRank, sb + FirstN, out + FirstN, smem, start);
}

template <int Wm, int Wn, int Wk, int Wwm, int Wwn, int Ws,
          int Om, int On, int Ok, int Owm, int Own, int Os, int Threads, int WvGroupRows, int OGroupRows,
          bool SplitWvTail, bool SplitOTail, int PrefetchMask, bool RowFringe,
          bool BalanceO = false, bool GroupOColumns = false, int QuantRowThreads = 128, bool PackedAmax = false>
CUTLASS_DEVICE void run(int m, const void* x, const float* x_scale,
        const void* wv, const float* wv_scale, const void* wo, const float* wo_scale,
        void* mid_bf16, void* mid_fp8, float* mid_scale, void* y, char* smem) {
    using Fp8 = cutlass::float_e4m3_t;
    using Bf16 = cutlass::bfloat16_t;
    constexpr bool column_warps = Wm == 256 && Wn == 256 && Om == 256 && On == 160 && PrefetchMask == 0;
    using Wv = ProjectionTile<Wm, Wn, Wk, Wwm, Wwn, Ws, false, column_warps>;
    constexpr bool kPartialOBlock = 32 * (Om / Owm) * (On / Own) < Threads;
    using O = ProjectionTile<Om, On, Ok, Owm, Own, Os, false, column_warps, kPartialOBlock>;
    static_assert(Wv::ThreadNum == Threads);
    static_assert(kPartialOBlock ? !BalanceO && !GroupOColumns && !RowFringe &&
                                      !SplitOTail && !(PrefetchMask & 2)
                                 : O::ThreadNum == Threads);
    static_assert(!RowFringe || (PrefetchMask == 3 && !SplitWvTail && !SplitOTail));
    static_assert(kGroupRank % Wn == 0 && kHidden % 16 == 0 && On % 16 == 0);

    auto* bf16 = static_cast<Bf16*>(mid_bf16);
    auto* fp8 = static_cast<Fp8*>(mid_fp8);
    const int cta = blockIdx.x;
    const int ctas = gridDim.x;
    constexpr int wv_n_tiles = kGroupRank / Wn;
    const auto grid = sail::cooperative_groups::this_grid();
    constexpr bool small_tiles = Wm == 16 && Om == 16 && Wn == On && (On == 64 || On == 128);
    const int wv_m_tiles = (m + Wm - 1) / Wm;
    const DenseGemmTileSchedulerParams wv_params(m, kGroupRank, kInputRank);
    DenseGemmScheduler<Wm, Wn, WvGroupRows> wv_scheduler(wv_params);
    const int wv_tiles = wv_m_tiles * kGroups * wv_n_tiles;
    int wv_full_tiles = wv_tiles;
    if constexpr (SplitWvTail) {
        // Use otherwise idle CTAs to split the final partial wave into half-N tiles.
        if (wv_tiles % ctas * 2 <= ctas)
            wv_full_tiles = wv_tiles / ctas * ctas;
    }
    auto wv_coords = [&](int task, int& group, uint32_t& m_tile, uint32_t& n_tile) {
        const int tiles_per_group = wv_m_tiles * wv_n_tiles;
        // Spread consecutive CTAs across Wv groups for the narrow projection.
        group = small_tiles ? task % kGroups : task / tiles_per_group;
        const int local_tile = small_tiles ? task / kGroups : task % tiles_per_group;
        if constexpr (WvGroupRows == 1) {
            m_tile = local_tile / wv_n_tiles;
            n_tile = local_tile % wv_n_tiles;
        } else {
            wv_scheduler.get_swizzled_block_idx(wv_m_tiles, local_tile, m_tile, n_tile);
        }
    };
    if constexpr (RowFringe) {
        using WvOverlap = ProjectionTile<Wm, Wn, Wk, Wwm, Wwn, Ws, true>;
        using WvFringe = ProjectionTile<256, Wn, Wk, 256 * Wwm / Wm, Wwn, Ws>;
        static_assert(WvFringe::ThreadNum == Threads);
        project_with_row_fringe<WvOverlap, WvFringe, Wm, 256, Wn, kInputRank, kGroupRank,
            kGroups * kInputRank, kMidRank, kGroups, WvGroupRows>(
                m, static_cast<const Fp8*>(x), x_scale, static_cast<const Fp8*>(wv), wv_scale, bf16, smem);
    } else if constexpr (PrefetchMask & 1) {
        using PrefetchWv = ProjectionTile<Wm, Wn, Wk, Wwm, Wwn, Ws, true>;
        project_prefetched_tiles<PrefetchWv, Wm, Wn, kInputRank, kGroupRank,
            kGroups * kInputRank, kMidRank, kGroups>(m, wv_full_tiles, wv_coords,
                static_cast<const Fp8*>(x), x_scale, static_cast<const Fp8*>(wv), wv_scale, bf16, smem);
    } else {
        for (int task = cta; task < wv_full_tiles; task += ctas) {
            int group;
            uint32_t m_tile, n_tile;
            wv_coords(task, group, m_tile, n_tile);
            gemm_tile<Wv, Wm, Wn, kInputRank, kGroupRank, kGroups * kInputRank, kMidRank, true>(
                m, m_tile, n_tile, static_cast<const Fp8*>(x) + group * kInputRank, x_scale + group,
                static_cast<const Fp8*>(wv) + group * kGroupRank * kInputRank, wv_scale + group * kGroupRank,
                bf16 + group * kGroupRank, smem);
        }
    }
    if constexpr (SplitWvTail) {
        constexpr int HalfN = Wn / 2;
        using WvHalf = ProjectionTile<Wm, HalfN, Wk, Wwm / 2, Wwn, Ws>;
        static_assert(HalfN % Wwn == 0 && WvHalf::ThreadNum == Threads);
        if (cta < (wv_tiles - wv_full_tiles) * 2) {
            int group;
            uint32_t m_tile, n_tile;
            wv_coords(wv_full_tiles + cta / 2, group, m_tile, n_tile);
            const int channel = group * kGroupRank + n_tile * Wn;
            gemm_tile<WvHalf, Wm, HalfN, kInputRank, Wn, kGroups * kInputRank, kMidRank, true>(
                m, m_tile, cta % 2, static_cast<const Fp8*>(x) + group * kInputRank, x_scale + group,
                static_cast<const Fp8*>(wv) + channel * kInputRank, wv_scale + channel,
                bf16 + channel, smem);
        }
    }
    grid.sync();

    constexpr int kRowsPerCta = Threads / QuantRowThreads;
    for (int row = cta * kRowsPerCta; row < m; row += ctas * kRowsPerCta)
        quantize_rows<Threads, QuantRowThreads, PackedAmax>(row, m, bf16, fp8, mid_scale, smem);
    grid.sync();

    // Wv and quantization use the full CTA. O can run with fewer warps
    // because its mainloop uses a counted barrier and O is the last phase.
    if constexpr (kPartialOBlock) {
        if (threadIdx.x >= O::ThreadNum)
            return;
    }

    if constexpr (BalanceO) {
        static_assert(!SplitOTail && (Om == 32 || Om == 64 || Om == 192 || Om == 512));
        const auto* weights = static_cast<const Fp8*>(wo);
        auto* out = static_cast<Bf16*>(y);
        if constexpr (Om == 512) {
            using NarrowO = ProjectionTile<Om, 128, Ok, 32, 128, Os>;
            static_assert(NarrowO::ThreadNum == Threads && On == 144);
            project_balanced_o<NarrowO, O, Om, 144, false>(
                m, fp8, mid_scale, weights, wo_scale, out, smem);
        } else if constexpr (Om == 192) {
            using WideO = ProjectionTile<Om, 192, Ok, Owm, Own * 3 / 2, Os>;
            static_assert(WideO::ThreadNum == Threads && On == 128);
            static_assert((Om + 192) * Ok * Os <= (Wm + Wn) * Wk * Ws);
            project_balanced_o<O, WideO, Om, 192, true>(
                m, fp8, mid_scale, weights, wo_scale, out, smem);
        } else {
            using WideO = ProjectionTile<Om, 160, Ok, 16, 80, Os>;
            static_assert(WideO::ThreadNum == Threads && On == 128);
            static_assert((Om + 160) * Ok * Os <= (Wm + Wn) * Wk * Ws);
            project_balanced_o<O, WideO, Om, 160, true>(
                m, fp8, mid_scale, weights, wo_scale, out, smem);
        }
        return;
    }
    if constexpr (GroupOColumns) {
        static_assert(Om == 256 && On == 320 && Ok == 128 && Os == 3 && !SplitOTail);
        using O256 = ProjectionTile<Om, 256, Ok, 64, 64, Os, true>;
        using O320 = ProjectionTile<Om, On, Ok, Owm, Own, Os, true>;
        project_o_column_groups<O256, O320, OGroupRows, 5>(
            m, fp8, mid_scale, static_cast<const Fp8*>(wo), wo_scale, static_cast<Bf16*>(y), smem);
        return;
    }
    const DenseGemmTileSchedulerParams o_params(m, kHidden, kMidRank);
    DenseGemmScheduler<Om, On, OGroupRows> scheduler(o_params);
    const auto* weight_o = static_cast<const Fp8*>(wo);
    auto* out = static_cast<Bf16*>(y);
    auto project_o = [&](uint32_t m_tile, uint32_t n_tile) {
        if constexpr (small_tiles)
            n_tile = swizzle_small_o_column<On>(n_tile);
        gemm_tile<O, Om, On, kMidRank, kHidden, kMidRank, kHidden, false>(
            m, m_tile, n_tile, fp8, mid_scale, weight_o, wo_scale, out, smem);
    };
    uint32_t o_m_tile, o_n_tile;
    const int o_tiles = scheduler.num_blocks;
    int o_full_tiles = o_tiles;
    if constexpr (SplitOTail) {
        const int remainder = o_tiles % ctas;
        if (remainder * 2 <= ctas)
            o_full_tiles -= remainder;
    }
    if constexpr (RowFringe) {
        using OOverlap = ProjectionTile<Om, On, Ok, Owm, Own, Os, true>;
        using OFringe = ProjectionTile<128, On, Ok, 128 * Owm / Om, Own, Os>;
        static_assert(OFringe::ThreadNum == Threads);
        project_with_row_fringe<OOverlap, OFringe, Om, 128, On, kMidRank, kHidden,
            kMidRank, kHidden, 1, OGroupRows>(m, fp8, mid_scale, weight_o, wo_scale, out, smem);
    } else if constexpr (PrefetchMask & 2) {
        using PrefetchO = ProjectionTile<Om, On, Ok, Owm, Own, Os, true>;
        auto o_coords = [&](int task, int& group, uint32_t& mi, uint32_t& ni) {
            group = 0;
            scheduler.get_swizzled_block_idx(scheduler.num_aligned_m_blocks, task, mi, ni);
        };
        project_prefetched_tiles<PrefetchO, Om, On, kMidRank, kHidden, kMidRank, kHidden, 1>(
            m, o_full_tiles, o_coords, fp8, mid_scale, weight_o, wo_scale, out, smem);
    } else if constexpr (SplitOTail) {
        for (int task = cta; task < o_full_tiles; task += ctas) {
            scheduler.get_swizzled_block_idx(scheduler.num_aligned_m_blocks, task, o_m_tile, o_n_tile);
            project_o(o_m_tile, o_n_tile);
        }
    } else {
        while (scheduler.fetch_next_work(o_m_tile, o_n_tile))
            project_o(o_m_tile, o_n_tile);
    }
    if constexpr (SplitOTail) {
        constexpr int HalfN = On / 2;
        using OHalf = ProjectionTile<Om, HalfN, Ok, Owm / 2, Own, Os>;
        static_assert(kHidden % On == 0 && HalfN % Own == 0 && OHalf::ThreadNum == Threads);
        if (cta < (o_tiles - o_full_tiles) * 2) {
            scheduler.get_swizzled_block_idx(scheduler.num_aligned_m_blocks,
                o_full_tiles + cta / 2, o_m_tile, o_n_tile);
            const int channel = o_n_tile * On;
            gemm_tile<OHalf, Om, HalfN, kMidRank, On, kMidRank, kHidden, false>(
                m, o_m_tile, cta % 2, fp8, mid_scale,
                weight_o + int64_t(channel) * kMidRank, wo_scale + channel, out + channel, smem);
        }
    }

}

} // namespace deep_gemm::v41f_projection
