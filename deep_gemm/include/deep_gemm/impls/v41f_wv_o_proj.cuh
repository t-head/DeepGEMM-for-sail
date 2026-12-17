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
#include <deep_gemm/tix/ld_st.cuh>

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
          bool FullRowTiles = false, class TileCoords>
CUTLASS_DEVICE void project_prefetched_tiles(int m, int num_tiles, TileCoords coords,
        const cutlass::float_e4m3_t* a, const float* sa,
        const cutlass::float_e4m3_t* b, const float* sb,
        cutlass::bfloat16_t* d, char* smem, int first_task = -1) {
    using Pipeline = ProjectionPipeline<Config, K, N, ARow, DRow, Groups>;
    using Tile = typename Pipeline::Tile;
    int task = first_task < 0 ? int(blockIdx.x) : first_task;
    if (task >= num_tiles)
        return;
    const int rows = FullRowTiles ? BlockM : m;
    const auto get_tile = [&](int index) {
        int group;
        uint32_t row, col;
        coords(index, group, row, col);
        if constexpr (FullRowTiles) {
            // Rebase full tiles so the pipeline can use a constant row extent.
            const int first_row = int(row) * BlockM;
            return Tile{a + int64_t(first_row) * ARow + group * K, b + group * N * K,
                        sa + first_row * Groups + group, sb + group * N,
                        d + int64_t(first_row) * DRow + group * N, 0, int(col) * BlockN};
        }
        return Tile{a + group * K, b + group * N * K, sa + group, sb + group * N,
                    d + group * N, int(row) * BlockM, int(col) * BlockN};
    };
    Pipeline pipeline(rows, smem);
    int stage = 0;
    Tile tile = get_tile(task);
    pipeline.prefill(pipeline.operands(tile, rows), stage);
    for (; task < num_tiles; task += gridDim.x) {
        const auto accum = pipeline.multiply(pipeline.operands(tile, rows), tile, rows, stage);
        const int scale_stage = Pipeline::scale_stage(stage);
        const Tile output = tile;
        const bool has_next = task + gridDim.x < num_tiles;
        if (has_next) {
            tile = get_tile(task + gridDim.x);
            // The next tile fills all stages except the one holding the current scales.
            stage = (scale_stage + 1) % Config::Stages;
            pipeline.prefill(pipeline.operands(tile, rows), stage);
            cute::cp_async_wait<Config::Stages - 1>();
        } else {
            cute::cp_async_wait<0>();
        }
        Config::barrier();
        pipeline.store(accum, output, rows, scale_stage);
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

// Each 39-task wave covers every O column for one row tile.
template <class Narrow, class Wide, int WideStride, bool SingleRow, int Threads, bool WideLast>
CUTLASS_DEVICE void project_balanced_o(int m,
        const cutlass::float_e4m3_t* a, const float* sa,
        const cutlass::float_e4m3_t* b, const float* sb,
        cutlass::bfloat16_t* out, char* smem) {
    constexpr int kTiles = 39;
    constexpr int kWideTiles = (kHidden - kTiles * Narrow::N) / (Wide::N - Narrow::N);
    static_assert((SingleRow || Narrow::M == Wide::M) && Wide::N > Narrow::N);
    static_assert(kWideTiles > 0 && kWideTiles < kTiles);
    static_assert(kWideTiles * Wide::N + (kTiles - kWideTiles) * Narrow::N == kHidden);
    constexpr int M = Narrow::M;
    if constexpr (WideStride == 0 || WideLast) {
        static_assert(SingleRow);
        const int tile = blockIdx.x;
        if (tile >= kTiles)
            return;
        constexpr int first_wide = kTiles - kWideTiles;
        const int wide_before = WideLast ? max(0, tile - first_wide) : tile * kWideTiles / kTiles;
        const bool wide = WideLast ? tile >= first_wide : (tile + 1) * kWideTiles / kTiles > wide_before;
        const int channel = tile * Narrow::N + wide_before * (Wide::N - Narrow::N);
        const auto* weight = b + int64_t(channel) * kMidRank;
        if (wide && threadIdx.x < Wide::ThreadNum)
            gemm_tile<Wide, Wide::M, Wide::N, kMidRank, Wide::N, kMidRank, kHidden, false>(
                m, 0, 0, a, sa, weight, sb + channel, out + channel, smem);
        else if (!wide && threadIdx.x < Narrow::ThreadNum)
            gemm_tile<Narrow, M, Narrow::N, kMidRank, Narrow::N, kMidRank, kHidden, false>(
                m, 0, 0, a, sa, weight, sb + channel, out + channel, smem);
    } else {
        static_assert((kWideTiles - 1) * WideStride < kTiles);
        static_assert(SingleRow || Wide::ThreadNum == Narrow::ThreadNum);
        static_assert(Wide::ThreadNum <= Narrow::ThreadNum);
        if constexpr (Narrow::ThreadNum < Threads) {
            if (threadIdx.x >= Narrow::ThreadNum)
                return;
        }
        const int rows = (m + M - 1) / M;
        for (int task = blockIdx.x; task < rows * kTiles; task += gridDim.x) {
            const int row = task / kTiles;
            const int tile = task % kTiles;
            const int wide_before = min(kWideTiles, (tile + WideStride - 1) / WideStride);
            const int channel = tile * Narrow::N + wide_before * (Wide::N - Narrow::N);
            const auto* weight = b + int64_t(channel) * kMidRank;
            const bool wide = tile % WideStride == 0 && tile / WideStride < kWideTiles;
            if (wide) {
                if constexpr (Wide::ThreadNum < Narrow::ThreadNum) {
                    if (threadIdx.x >= Wide::ThreadNum)
                        return;
                }
                gemm_tile<Wide, M, Wide::N, kMidRank, Wide::N, kMidRank, kHidden, false>(
                    m, row, 0, a, sa, weight, sb + channel, out + channel, smem);
            } else {
                gemm_tile<Narrow, M, Narrow::N, kMidRank, Narrow::N, kMidRank, kHidden, false>(
                    m, row, 0, a, sa, weight, sb + channel, out + channel, smem);
            }
        }
    }
}

// Two column widths balance the number of O tiles in the final wave.
template <class Narrow, class Wide>
CUTLASS_DEVICE void project_o_two_row_tiles(int m, const ProjectionFp8* fp8, const float* mid_scale,
        const ProjectionFp8* wo, const float* wo_scale, ProjectionBf16* y, char* smem) {
    constexpr int kCtas = 39;
    constexpr int kSecondTiles = kHidden / Narrow::N;
    constexpr int kFirstTiles = kCtas - kSecondTiles;
    constexpr int kWideTiles = (kHidden - kFirstTiles * Narrow::N) / (Wide::N - Narrow::N);
    static_assert(kHidden % Narrow::N == 0 && kWideTiles > 0 && kWideTiles < kFirstTiles);
    static_assert(kWideTiles * Wide::N + (kFirstTiles - kWideTiles) * Narrow::N == kHidden);
    static_assert(Narrow::M == Wide::M && Narrow::ThreadNum == Wide::ThreadNum);

    // Give the first row tile 19 CTAs and the second 20, covering all 5120 columns in each.
    const bool first = blockIdx.x < kFirstTiles;
    const int slot = first ? blockIdx.x : blockIdx.x - kFirstTiles;
    const int column = slot * Narrow::N + (first ? min(slot, kWideTiles) * (Wide::N - Narrow::N) : 0);
    const auto* weight = wo + int64_t(column) * kMidRank;
    auto* out = y + column;
    if (first && slot < kWideTiles) {
        using Pipe = ProjectionPipeline<Wide, kMidRank, Wide::N, kMidRank, kHidden, 1>;
        const typename Pipe::Tile tile{fp8, weight, mid_scale, wo_scale + column, out, 0, 0};
        Pipe pipe(m, smem);
        const auto operands = pipe.operands(tile, m);
        const auto compute = [&](auto partition) {
            constexpr auto Part = decltype(partition)::value;
            const auto accum = pipe.template multiply<Part>(operands, tile, m, 0);
            cute::cp_async_wait<0>();
            Wide::barrier();
            pipe.template store<Part>(accum, tile, m, Pipe::scale_stage(0));
        };
        const int group = threadIdx.x / 128;
        if (group == 0)
            compute(cute::C<OColumnPartition::WideCol0>{});
        else if (group == 1)
            compute(cute::C<OColumnPartition::WideCol1>{});
        else if (group == 2)
            compute(cute::C<OColumnPartition::WideCol2>{});
        else
            compute(cute::C<OColumnPartition::WideCol3>{});
    } else {
        gemm_tile<Narrow, Narrow::M, Narrow::N, kMidRank, Narrow::N, kMidRank, kHidden, false>(
            m, first ? 0 : 1, 0, fp8, mid_scale, weight, wo_scale + column, out, smem);
    }
}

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


// Give quantization its own register allocation to avoid spilling in the wide O GEMM.
template <int Threads>
__device__ __noinline__ void quantize_full_tile_rows(int begin, int end, const cutlass::bfloat16_t* bf16,
        cutlass::float_e4m3_t* fp8, float* scales, char* smem) {
    quantize_rows<Threads, 32, true>(begin, end, bf16, fp8, scales, smem);
}

// Publish each Wv row tile independently so CTAs with one Wv tile can start O early.
template <class Wv, int Threads, int Ok, bool FullRowTiles>
CUTLASS_DEVICE void project_overlapped_rows(int m, const cutlass::float_e4m3_t* x, const float* x_scale,
        const cutlass::float_e4m3_t* wv, const float* wv_scale,
        const cutlass::float_e4m3_t* wo, const float* wo_scale,
        cutlass::bfloat16_t* bf16, cutlass::float_e4m3_t* fp8, float* scales, cutlass::bfloat16_t* y, char* smem) {
    constexpr int BlockM = Wv::M;
    constexpr int BlockN = Wv::N;
    constexpr int kCtas = 39;
    constexpr int kColumnsPerGroup = kGroupRank / BlockN;
    constexpr int kWvTilesPerRow = kGroups * kColumnsPerGroup;
    constexpr int kLateCtas = 2 * kWvTilesPerRow - kCtas;
    constexpr int kRowsPerCta = Threads / 32;
    static_assert(BlockM == 224 && BlockN == 256 && Wv::Stages == 4 && Threads == 512);
    const int tile_rows = FullRowTiles ? BlockM : m;

    const int cta = blockIdx.x;
    auto* ready = reinterpret_cast<uint32_t*>(scales + ((m + 31) & ~31));
    if (cta == 0 && threadIdx.x == 0) {
        ready[0] = ready[8] = 0;     // Wv completions for the two row tiles.
        ready[16] = ready[24] = 0;   // Written FP8 rows and scales.
    }
    const auto grid = cooperative_groups::this_grid();
    auto initialized = grid.barrier_arrive();
    using Pipeline = ProjectionPipeline<Wv, kInputRank, kGroupRank, kGroups * kInputRank, kMidRank, kGroups>;
    const auto make_tile = [&](int task) {
        const int row = task / kWvTilesPerRow;
        const int col = task % kWvTilesPerRow;
        const int group = col / kColumnsPerGroup;
        const int first_row = FullRowTiles ? row * BlockM : 0;
        return typename Pipeline::Tile{x + int64_t(first_row) * kGroups * kInputRank + group * kInputRank,
            wv + int64_t(group) * kGroupRank * kInputRank,
            x_scale + first_row * kGroups + group, wv_scale + group * kGroupRank,
            bf16 + int64_t(first_row) * kMidRank + group * kGroupRank,
            FullRowTiles ? 0 : row * BlockM, (col % kColumnsPerGroup) * BlockN};
    };
    const int ctas = gridDim.x;
    Pipeline wv_pipeline(tile_rows, smem);
    int stage = 0;
    auto tile = make_tile(cta);
    wv_pipeline.prefill(wv_pipeline.operands(tile, tile_rows), stage);
    for (int task = cta; task < 2 * kWvTilesPerRow; task += ctas) {
        const auto accum = wv_pipeline.multiply(wv_pipeline.operands(tile, tile_rows), tile, tile_rows, stage);
        const int scale_stage = Pipeline::scale_stage(stage);
        const auto output = tile;
        if (task + ctas < 2 * kWvTilesPerRow) {
            tile = make_tile(task + ctas);
            stage = (scale_stage + 1) % Wv::Stages;
            wv_pipeline.prefill(wv_pipeline.operands(tile, tile_rows), stage);
            cute::cp_async_wait<Wv::Stages - 1>();
        } else {
            cute::cp_async_wait<0>();
        }
        Wv::barrier();
        wv_pipeline.store(accum, output, tile_rows, scale_stage);
        if (task == cta)
            grid.barrier_wait(static_cast<decltype(initialized)&&>(initialized));
        if (threadIdx.x == 0)
            tix::atomic_add_rel(ready + (task / kWvTilesPerRow) * 8, 1u);
    }

    const bool early = cta >= kLateCtas;
    const int cohort = early ? kCtas - kLateCtas : kLateCtas;
    const int slot = early ? cta - kLateCtas : cta;
    const int first = early ? 0 : BlockM;
    const int last = early ? BlockM : m;
    const int row_counter = early ? 0 : 8;
    const auto wait_for_rows = [&](int index, uint32_t expected) {
        if (threadIdx.x == 0)
            while (tix::ld_acq(ready + index) < expected) {}
        __syncthreads();
    };
    wait_for_rows(row_counter, kWvTilesPerRow);
    int rows = 0;
    if constexpr (FullRowTiles) {
        // Balance the second row tile's quantization across 24 late CTAs.
        constexpr int kQuantCtas = kLateCtas - 1;
        static_assert((kCtas - kLateCtas) * kRowsPerCta == BlockM);
        if (early || slot < kQuantCtas) {
            const int begin = early ? slot * kRowsPerCta : first + slot * BlockM / kQuantCtas;
            const int end = early ? begin + kRowsPerCta : first + (slot + 1) * BlockM / kQuantCtas;
            quantize_full_tile_rows<Threads>(begin, end, bf16, fp8, scales, smem);
            rows = end - begin;
        }
    } else {
        for (int row = first + slot * kRowsPerCta; row < last; row += cohort * kRowsPerCta) {
            quantize_rows<Threads, 32, true>(row, last, bf16, fp8, scales, smem);
            rows += min(kRowsPerCta, last - row);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && rows)
        tix::atomic_add_rel(ready + 16 + row_counter, uint32_t(rows));
    wait_for_rows(16 + row_counter, last - first);

    const auto project = [&](auto width_tag, auto stages_tag, int column) {
        constexpr int Width = decltype(width_tag)::value;
        constexpr int Stages = decltype(stages_tag)::value;
        constexpr int WarpM = Width >= 256 ? 112 : 32;
        constexpr int WarpN = Width == 384 ? 48 : (Width == 256 ? 32 : Width / 2);
        constexpr int Active = (BlockM / WarpM) * (Width / WarpN) * 32;
        using Config = ProjectionTile<BlockM, Width, Ok, WarpM, WarpN, Stages, false, false, Active < Threads>;
        // Full row tiles can use local descriptors and skip the tail predicates.
        const int row_offset = FullRowTiles ? first : 0;
        if (threadIdx.x < Active)
            gemm_tile<Config, BlockM, Width, kMidRank, Width, kMidRank, kHidden, false>(
                tile_rows, FullRowTiles || early ? 0 : 1, 0, fp8 + int64_t(row_offset) * kMidRank,
                scales + row_offset, wo + int64_t(column) * kMidRank,
                wo_scale + column, y + int64_t(row_offset) * kHidden + column, smem);
    };
    using cute::Int;
    const auto project_cohort = [&](auto count, auto narrow, auto wide, auto stages) {
        constexpr int Ctas = decltype(count)::value;
        constexpr int Narrow = decltype(narrow)::value;
        constexpr int Wide = decltype(wide)::value;
        constexpr int WideTiles = (kHidden - Ctas * Narrow) / (Wide - Narrow);
        static_assert(WideTiles > 0 && WideTiles < Ctas);
        static_assert(WideTiles * Wide + (Ctas - WideTiles) * Narrow == kHidden);
        const int column = slot * Narrow + min(slot, WideTiles) * (Wide - Narrow);
        if (slot < WideTiles)
            project(wide, stages, column);
        else
            project(narrow, stages, column);
    };
    if (early)
        project_cohort(Int<kCtas - kLateCtas>{}, Int<256>{}, Int<384>{}, Int<3>{});
    else
        project_cohort(Int<kLateCtas>{}, Int<192>{}, Int<224>{}, Int<4>{});
}

// Thirty-one 128-column CTAs and eight 144-column CTAs cover all O columns.
template <bool PrefetchWeights, int Width>
CUTLASS_DEVICE void project_full_row_o(int m, int column, const ProjectionFp8* fp8, const float* mid_scale,
        const ProjectionFp8* wo, const float* wo_scale, ProjectionBf16* y, char* smem) {
    constexpr bool Wide = Width == 144;
    using Config = ProjectionTile<384, Width, 128, 48, Wide ? 144 : 64, 3, true, true, Wide, false, Wide>;
    using Pipe = ProjectionPipeline<Config, kMidRank, Width, kMidRank, kHidden, 1>;
    const typename Pipe::Tile tile{fp8, wo + int64_t(column) * kMidRank,
                                  mid_scale, wo_scale + column, y + column, 0, 0};
    Pipe pipe(m, smem);
    const auto operands = pipe.operands(tile, m);
    if constexpr (PrefetchWeights) {
        pipe.template prefill_o_operand<true>(operands);
    } else {
        // The first B stages were issued after Wv and ran during quantization.
        cute::cp_async_wait<0>();
        pipe.template prefill_o_operand<false>(operands);
        const auto finish = [&](auto part) {
            constexpr auto Part = decltype(part)::value;
            const auto accum = pipe.template multiply<Part>(operands, tile, m, 0);
            cute::cp_async_wait<0>();
            Config::barrier();
            pipe.template store<Part>(accum, tile, m, Pipe::scale_stage(0));
        };
        if constexpr (Wide) {
            if (threadIdx.x < 256)
                finish(cute::C<OColumnPartition::Left>{});
            else
                finish(cute::C<OColumnPartition::Right>{});
        } else {
            finish(cute::C<OColumnPartition::Full>{});
        }
    }
}

template <bool PrefetchWeights, class Config>
CUTLASS_DEVICE void project_prefetched_register_o(int m, int column, const ProjectionFp8* fp8,
        const float* mid_scale, const ProjectionFp8* wo, const float* wo_scale, ProjectionBf16* y, char* smem) {
    if (threadIdx.x >= Config::ThreadNum)
        return;

    using Pipe = ProjectionPipeline<Config, kMidRank, Config::N, kMidRank, kHidden, 1>;
    const typename Pipe::Tile tile{fp8, wo + int64_t(column) * kMidRank,
                                  mid_scale, wo_scale + column, y + column, 0, 0};
    Pipe pipe(m, smem);
    const auto operands = pipe.operands(tile, m);
    if constexpr (PrefetchWeights) {
        pipe.template prefill_o_operand<true>(operands);
    } else {
        cute::cp_async_wait<0>();
        pipe.template prefill_o_operand<false>(operands);
        const auto finish = [&](auto partition) {
            constexpr auto Part = decltype(partition)::value;
            const auto accum = pipe.template multiply<Part>(operands, tile, m, 0);
            cute::cp_async_wait<0>();
            Config::barrier();
            pipe.template store<Part>(accum, tile, m, Pipe::scale_stage(0));
        };
        if constexpr (Config::MainM != Config::M) {
            if (threadIdx.x >= Config::MainThreads)
                finish(cute::C<OColumnPartition::LastRows>{});
            else
                finish(cute::C<OColumnPartition::MainRows>{});
        } else {
            finish(cute::C<OColumnPartition::Full>{});
        }
    }
}

template <int Wm, int Wn, int Wk, int Wwm, int Wwn, int Ws,
          int Om, int On, int Ok, int Owm, int Own, int Os, int Threads, int WvGroupRows, int OGroupRows,
          bool SplitWvTail, bool SplitOTail, int PrefetchMask, bool RowFringe,
          bool GroupOColumns = false, int QuantRowThreads = 128, bool PackedAmax = false,
          int OWideN = 0, int OWideWarpM = 0, int OWideWarpN = 0, int OWideStride = 1, bool OSingleRow = false,
          bool RegisterWv = false, int FixedRows = 0, bool OverlapRows = false, bool ExtraWvWeightStage = false,
          int OWideBlockM = 0, bool OWideLast = false, bool StaggerO = false, bool PrefetchRegisterO = false,
          bool SplitRows = false>
CUTLASS_DEVICE void run(int runtime_rows, const void* x, const float* x_scale,
        const void* wv, const float* wv_scale, const void* wo, const float* wo_scale,
        void* mid_bf16, void* mid_fp8, float* mid_scale, void* y, char* smem) {
    using Fp8 = cutlass::float_e4m3_t;
    using Bf16 = cutlass::bfloat16_t;
    const int m = FixedRows != 0 ? FixedRows : runtime_rows;
    constexpr bool column_warps = (Wm == 224 || Wm == 256) && Wn == 256 &&
                                  (Om == 224 || Om == 256) && (On == 160 || OWideLast) && PrefetchMask == 0;
    using Wv = ProjectionTile<Wm, Wn, Wk, Wwm, Wwn, Ws, false, column_warps, false, ExtraWvWeightStage>;
    constexpr bool kPartialOBlock = 32 * (Om / Owm) * (On / Own) < Threads;
    using O = ProjectionTile<Om, On, Ok, Owm, Own, Os, false, column_warps, kPartialOBlock>;
    static_assert(Wv::ThreadNum == Threads);
    static_assert(kPartialOBlock ? !GroupOColumns && !RowFringe &&
                                      !SplitOTail && !(PrefetchMask & 2)
                                 : O::ThreadNum == Threads);
    static_assert(!RowFringe || (PrefetchMask == 3 && !SplitWvTail && !SplitOTail));
    static_assert(kGroupRank % Wn == 0 && kHidden % 16 == 0 && On % 16 == 0);

    auto* bf16 = static_cast<Bf16*>(mid_bf16);
    auto* fp8 = static_cast<Fp8*>(mid_fp8);
    if constexpr (OverlapRows) {
        static_assert(!RegisterWv && !SplitWvTail && !SplitOTail && !RowFringe);
        static_assert(FixedRows == 0 || FixedRows == 2 * Wm);
        using OverlapWv = ProjectionTile<Wm, Wn, Wk, Wwm, Wwn, Ws, true>;
        project_overlapped_rows<OverlapWv, Threads, Ok, FixedRows != 0>(m, static_cast<const Fp8*>(x), x_scale,
            static_cast<const Fp8*>(wv), wv_scale, static_cast<const Fp8*>(wo), wo_scale,
            bf16, fp8, mid_scale, static_cast<Bf16*>(y), smem);
        return;
    }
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
    using WvPipe = ProjectionPipeline<Wv, kInputRank, kGroupRank, kGroups * kInputRank, kMidRank, kGroups>;
    const auto register_o = [&](auto prefetch) {
        if constexpr (PrefetchRegisterO) {
            static_assert(RegisterWv && Threads == 512 && Os == 4 && (Om == 224 || Om == 256));
            static_assert(!GroupOColumns && !SplitOTail && !(PrefetchMask & 2));
            constexpr bool Fetch = decltype(prefetch)::value;
            const auto* weight = static_cast<const Fp8*>(wo);
            auto* out = static_cast<Bf16*>(y);
            constexpr bool SplitWideRows = Om == 256 && OWideLast;
            // Shift the narrow O weight stages past the live Wv scale slot during prefetch.
            constexpr int NarrowStagePadding = SplitWideRows ? 1024 : 0;
            using Narrow = ProjectionTile<Om, On, Ok, Owm, Own, Os, true, true, kPartialOBlock,
                                          false, false, false, NarrowStagePadding>;
            static_assert(WvPipe::template can_prefetch_o<Narrow>(), "Unsafe narrow O weight prefetch");
            if constexpr (OWideLast) {
                static_assert(On == 128 && OWideN == 144 && OSingleRow);
                constexpr int kFirstWide = 31;
                const int column = cta * On + max(0, cta - kFirstWide) * (OWideN - On);
                if (cta >= kFirstWide) {
                    using Wide = ProjectionTile<OWideBlockM, OWideN, Ok, OWideWarpM, OWideWarpN, Os, true, true, true,
                                                false, false, SplitWideRows>;
                    static_assert(WvPipe::template can_prefetch_o<Wide>(), "Unsafe wide O weight prefetch");
                    project_prefetched_register_o<Fetch, Wide>(m, column, fp8, mid_scale, weight, wo_scale, out, smem);
                } else {
                    project_prefetched_register_o<Fetch, Narrow>(m, column, fp8, mid_scale, weight, wo_scale, out, smem);
                }
            } else {
                static_assert(Om == 256 && On == 160 && OWideN == 0);
                project_prefetched_register_o<Fetch, Narrow>(m, cta * On, fp8, mid_scale, weight, wo_scale, out, smem);
            }
        }
    };
    if constexpr (RegisterWv) {
        static_assert(!SplitWvTail && !RowFringe && !(PrefetchMask & 1));
        constexpr int kColumnTiles = kGroups * wv_n_tiles;
        const bool active = cta < wv_tiles;
        int group = 0;
        uint32_t row = 0, column = 0;
        if (active)
            wv_coords(cta, group, row, column);
        const typename WvPipe::Tile tile{
            static_cast<const Fp8*>(x) + group * kInputRank,
            static_cast<const Fp8*>(wv) + group * kGroupRank * kInputRank,
            x_scale + group, wv_scale + group * kGroupRank,
            nullptr, int(row) * Wm, int(column) * Wn};
        WvPipe pipeline(m, smem);
        constexpr int PartialRows = PrefetchRegisterO && Wm == 224 ? 16 : 1;
        constexpr int Fp32Maxima = PrefetchRegisterO ? (Wm == 224 ? 2 : 1) : 0;
        // This prefetch plan is selected for exactly 224 rows and one Wv row tile.
        constexpr bool FullWvRows = PrefetchRegisterO && Wm == 224;
        // The O weight stages avoid the Wv scale slots still used in the epilogue.
        pipeline.template register_row_quant<kColumnTiles, PartialRows, Fp32Maxima, FullWvRows>(
            tile, m, active, group * wv_n_tiles + int(column), fp8, mid_scale,
            static_cast<uint16_t*>(mid_bf16), [&] { register_o(cute::true_type{}); });
    } else if constexpr (RowFringe) {
        using WvOverlap = ProjectionTile<Wm, Wn, Wk, Wwm, Wwn, Ws, true>;
        using WvFringe = ProjectionTile<256, Wn, Wk, 256 * Wwm / Wm, Wwn, Ws>;
        static_assert(WvFringe::ThreadNum == Threads);
        project_with_row_fringe<WvOverlap, WvFringe, Wm, 256, Wn, kInputRank, kGroupRank,
            kGroups * kInputRank, kMidRank, kGroups, WvGroupRows>(
                m, static_cast<const Fp8*>(x), x_scale, static_cast<const Fp8*>(wv), wv_scale, bf16, smem);
    } else if constexpr (PrefetchMask & 1) {
        using PrefetchWv = ProjectionTile<Wm, Wn, Wk, Wwm, Wwn, Ws, true>;
        project_prefetched_tiles<PrefetchWv, Wm, Wn, kInputRank, kGroupRank,
            kGroups * kInputRank, kMidRank, kGroups, SplitRows>(m, wv_full_tiles, wv_coords,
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
        // Split the warp tile along N when halving its M would break MMA alignment.
        constexpr bool halve_warp_m = Wwm % 32 == 0;
        constexpr int half_warp_m = halve_warp_m ? Wwm / 2 : Wwm;
        constexpr int half_warp_n = halve_warp_m ? Wwn : Wwn / 2;
        using WvHalf = ProjectionTile<Wm, HalfN, Wk, half_warp_m, half_warp_n, Ws>;
        static_assert(half_warp_n % 16 == 0 && WvHalf::ThreadNum == Threads);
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
    const auto full_row_o = [&](auto prefetch) {
        constexpr bool Prefetch = decltype(prefetch)::value;
        const int column = cta * 128 + max(0, cta - 31) * 16;
        const auto* weight = static_cast<const Fp8*>(wo);
        auto* out = static_cast<Bf16*>(y);
        if (cta < 31)
            project_full_row_o<Prefetch, 128>(m, column, fp8, mid_scale, weight, wo_scale, out, smem);
        else
            project_full_row_o<Prefetch, 144>(m, column, fp8, mid_scale, weight, wo_scale, out, smem);
    };
    if constexpr (StaggerO) {
        static_assert(Om == 384 && On == 128 && OWideN == 144 && Os == 3 && Threads == 512);
        full_row_o(cute::true_type{});
    }
    if constexpr (!RegisterWv) {
        grid.sync();
        constexpr int kRowsPerCta = Threads / QuantRowThreads;
        if constexpr (SplitRows) {
            // Give each CTA 13 or 14 consecutive rows in the 512-row plan.
            constexpr int kCtas = 39;
            constexpr int kRows = 2 * Om;
            static_assert((kRows + kCtas - 1) / kCtas <= kRowsPerCta);
            const int first = cta * kRows / kCtas;
            const int last = (cta + 1) * kRows / kCtas;
            quantize_rows<Threads, QuantRowThreads, PackedAmax>(first, last, bf16, fp8, mid_scale, smem);
        } else {
            for (int row = cta * kRowsPerCta; row < m; row += ctas * kRowsPerCta)
                quantize_rows<Threads, QuantRowThreads, PackedAmax>(row, m, bf16, fp8, mid_scale, smem);
        }
    }
    grid.sync();

    if constexpr (PrefetchRegisterO) {
        register_o(cute::false_type{});
        return;
    } else if constexpr (StaggerO) {
        full_row_o(cute::false_type{});
        return;
    } else if constexpr (SplitRows) {
        static_assert(Om == 256 && On == 256 && OWideN == 272 && OWideWarpM == 64 && OWideWarpN == 80 && Threads == 512);
        // The wide tile's overlapping warp layout is handled by WideCol0 through WideCol3.
        using WideO = ProjectionTile<Om, OWideN, Ok, 16, OWideN, Os, false, true, true>;
        project_o_two_row_tiles<O, WideO>(m, fp8, mid_scale, static_cast<const Fp8*>(wo), wo_scale,
                                         static_cast<Bf16*>(y), smem);
        return;
    } else if constexpr (OWideN != 0) {
        static_assert(!SplitOTail && !GroupOColumns && !(PrefetchMask & 2));
        constexpr int WideM = OWideBlockM != 0 ? OWideBlockM : Om;
        constexpr int wide_threads = 32 * (WideM / OWideWarpM) * (OWideN / OWideWarpN);
        static_assert(wide_threads <= Threads);
        using WideO = ProjectionTile<WideM, OWideN, Ok, OWideWarpM, OWideWarpN, Os,
                                     false, OWideLast, wide_threads < Threads>;
        project_balanced_o<O, WideO, OWideStride, OSingleRow, Threads, OWideLast>(m, fp8, mid_scale,
            static_cast<const Fp8*>(wo), wo_scale, static_cast<Bf16*>(y), smem);
        return;
    }

    // O is the last phase, so inactive warps may leave before its counted barriers.
    if constexpr (kPartialOBlock) {
        if (threadIdx.x >= O::ThreadNum)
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
