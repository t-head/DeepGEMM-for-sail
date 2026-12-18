#pragma once

#include <deep_gemm/common/api_cooperative_groups.cuh>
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
template <class Config, int BlockM, int BlockN, int K, int N, int ARow, int DRow, bool Grouped,
          bool SlabO = false, bool FullRows = false>
CUTLASS_DEVICE void gemm_tile(int m, int tile_m, int tile_n,
        const cutlass::float_e4m3_t* a, const float* sa,
        const cutlass::float_e4m3_t* b, const float* sb,
        cutlass::bfloat16_t* d, char* smem) {
    using Pipeline = ProjectionPipeline<Config, K, N, ARow, DRow, Grouped ? kGroups : 1, SlabO>;
    const typename Pipeline::Tile tile{a, b, sa, sb, d, tile_m * BlockM, tile_n * BlockN};
    Pipeline pipeline(m, smem);
    const auto operands = pipeline.operands(tile, m);
    auto accum = pipeline.multiply(operands, tile, m, 0);
    cute::cp_async_wait<0>();
    Config::barrier();
    pipeline.template store<OColumnPartition::Full, FullRows>(accum, tile, m, Pipeline::scale_stage(0));
}

CUTLASS_DEVICE float bf16_code_to_float(uint32_t bits) {
    return __uint_as_float((bits & 0xffffu) << 16);
}

// Quantize several independent rows per CTA while sharing the block barriers.
template <int Threads, int RowThreads, bool PackedAmax = false, int OutputStride = kMidRank,
          bool FullRows = false>
CUTLASS_DEVICE void quantize_rows(int first_row, int m, const cutlass::bfloat16_t* bf16,
        cutlass::float_e4m3_t* fp8, float* scales, char* smem) {
    constexpr int kPacks = kMidRank / 8;
    constexpr int kWarpsPerRow = RowThreads / 32;
    static_assert(RowThreads % 32 == 0 && Threads % RowThreads == 0 && kPacks % RowThreads == 0);
    const int tid = threadIdx.x;
    const int row = first_row + tid / RowThreads;
    const bool valid = FullRows || row < m;
    const int row_tid = tid % RowThreads;
    const int lane = row_tid % 32;
    auto* warp_max = reinterpret_cast<float*>(smem);
    auto* row_max = warp_max + (tid / RowThreads) * kWarpsPerRow;
    float max_abs = 0;
    uint32_t packed_max = 0;
    uint4 packs[kPacks / RowThreads];
    if (valid) {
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
            if (valid)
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
                if (valid)
                    scales[row] = amax * (1.0f / 448.0f);
                row_max[0] = __fdividef(448.0f, amax);
            }
        }
        __syncthreads();

        inverse = row_max[0];
    }

    if (valid) {
        const float inv = inverse;
        if constexpr (OutputStride != kMidRank) {
            // All lanes must finish reading this row before any overwrite it.
            static_assert(RowThreads == 32 && OutputStride == 2 * kMidRank);
            __syncwarp();
        }
        auto* codes = reinterpret_cast<uint2*>(fp8 + int64_t(row) * OutputStride);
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
          int PrefixWaves = 0, int PrefillAlignment = 0, class TileCoords>
CUTLASS_DEVICE void project_prefetched_tiles(int m, int num_tiles, TileCoords coords,
        const cutlass::float_e4m3_t* a, const float* sa,
        const cutlass::float_e4m3_t* b, const float* sb,
        cutlass::bfloat16_t* d, char* smem) {
    constexpr bool ChainTiles = PrefillAlignment != 0 && PrefixWaves == 0;
    using Pipeline = ProjectionPipeline<Config, K, N, ARow, DRow, Groups, false, false, false,
                                        PrefillAlignment, ChainTiles>;
    using Tile = typename Pipeline::Tile;
    int task = blockIdx.x;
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
    sail::cooperative_groups::grid_group::arrival_token prefix{};
    // Chained O already staged the first weight panel during quantization.
    if constexpr (ChainTiles && Groups == 1)
        pipeline.template prefill_o_operand<false>(pipeline.operands(tile, m));
    else
        pipeline.prefill(pipeline.operands(tile, m), stage);

    for (; task < num_tiles; task += gridDim.x) {
        Tile next = tile;
        // Chained tiles start their next loads during the K drain. On the
        // last iteration, reuse valid input panels and drain them on exit.
        if constexpr (ChainTiles)
            next = get_tile(task + (task + gridDim.x < num_tiles ? int(gridDim.x) : 0));
        const auto accum = pipeline.multiply(pipeline.operands(tile, m), tile, m, stage,
                                             nullptr, ChainTiles ? &next : nullptr);
        const int scale_stage = Pipeline::scale_stage(stage);
        const Tile output = tile;
        const bool has_next = task + gridDim.x < num_tiles;
        if constexpr (!ChainTiles) {
            if (has_next) {
                tile = get_tile(task + gridDim.x);
                stage = (scale_stage + 1) % Config::Stages;
                pipeline.prefill(pipeline.operands(tile, m), stage);
                cute::cp_async_wait<Config::Stages - 1>();
            } else {
                cute::cp_async_wait<0>();
            }
            Config::barrier();
        } else {
            tile = next;
            stage = (scale_stage + 1) % Config::Stages;
            if constexpr (Groups == 1) {
                cute::cp_async_wait<Config::Stages - 1>();
                Config::barrier();
            }
        }
        constexpr bool FullRows = PrefixWaves != 0 || PrefillAlignment >= BlockM;
        pipeline.template store<OColumnPartition::Full, FullRows>(accum, output, m, scale_stage);
        if (ChainTiles && !has_next) {
            cute::cp_async_wait<0>();
            Config::barrier();
        }
        if constexpr (PrefixWaves != 0 || (ChainTiles && Groups == kGroups)) {
            const auto grid = sail::cooperative_groups::this_grid();
            // Publish complete row pairs one full wave before the Wv tail.
            const int waves = ChainTiles ? num_tiles / 39 - 1 : PrefixWaves;
            if (task / 39 == waves - 1)
                prefix = grid.barrier_arrive();
            if (task / 39 == waves)
                grid.barrier_wait(static_cast<decltype(prefix)&&>(prefix));
        }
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
template <class Narrow, class Wide, int WideStride, bool SingleRow, int Threads, bool WideLast, int RowShift>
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
        static_assert(SingleRow || Wide::ThreadNum == Narrow::ThreadNum || Narrow::ThreadNum == Threads);
        static_assert(Wide::ThreadNum <= Narrow::ThreadNum);
        if constexpr (Narrow::ThreadNum < Threads) {
            if (threadIdx.x >= Narrow::ThreadNum)
                return;
        }
        const int rows = (m + M - 1) / M;
        for (int task = blockIdx.x; task < rows * kTiles; task += gridDim.x) {
            const int row = task / kTiles;
            // Rotate the second wave so different CTAs handle the wider columns.
            const int tile = (task + row * RowShift) % kTiles;
            const int wide_before = min(kWideTiles, (tile + WideStride - 1) / WideStride);
            const int channel = tile * Narrow::N + wide_before * (Wide::N - Narrow::N);
            const auto* weight = b + int64_t(channel) * kMidRank;
            const bool wide = tile % WideStride == 0 && tile / WideStride < kWideTiles;
            if (wide) {
                if (threadIdx.x < Wide::ThreadNum)
                    gemm_tile<Wide, M, Wide::N, kMidRank, Wide::N, kMidRank, kHidden, false>(
                        m, row, 0, a, sa, weight, sb + channel, out + channel, smem);
            } else {
                gemm_tile<Narrow, M, Narrow::N, kMidRank, Narrow::N, kMidRank, kHidden, false>(
                    m, row, 0, a, sa, weight, sb + channel, out + channel, smem);
            }
            // Inactive warps may be needed by the next, narrower tile.
            if constexpr (!SingleRow && Wide::ThreadNum < Narrow::ThreadNum)
                __syncthreads();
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
    const auto grid = sail::cooperative_groups::this_grid();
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
template <bool PrefetchWeights, int Width, bool FullRows>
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
            pipe.template store<Part, FullRows>(accum, tile, m, Pipe::scale_stage(0));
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

template <bool PrefetchWeights, class Config, int SuffixPanels, bool FullRows>
CUTLASS_DEVICE void project_prefetched_register_o(int m, int column, const ProjectionFp8* fp8,
        const float* mid_scale, const ProjectionFp8* wo, const float* wo_scale, ProjectionBf16* y, char* smem,
        const uint32_t* ready) {
    if (threadIdx.x >= Config::ThreadNum)
        return;

    using Pipe = ProjectionPipeline<Config, kMidRank, Config::N, kMidRank, kHidden, 1, false, true>;
    const typename Pipe::Tile tile{fp8, wo + int64_t(column) * kMidRank,
                                  mid_scale, wo_scale + column, y + column, 0, 0};
    Pipe pipe(m, smem);
    const auto operands = pipe.operands(tile, m);
    if constexpr (PrefetchWeights) {
        pipe.template prefill_o_operand<true>(operands);
    } else {
        cute::cp_async_wait<0>();
        if (threadIdx.x == 0)
            while (tix::ld_acq(ready) < (SuffixPanels == 32 ? 32 : 8)) {}
        if (threadIdx.x < 32)
            __syncwarp();
        pipe.template prefill_o_operand<false>(operands);
        const auto finish = [&](auto partition) {
            constexpr auto Part = decltype(partition)::value;
            const auto accum = pipe.template multiply<Part, false, SuffixPanels>(operands, tile, m, 0, ready + 32);
            if constexpr (!Pipe::DrainO) {
                cute::cp_async_wait<0>();
                Config::barrier();
            }
            pipe.template store<Part, FullRows>(accum, tile, m, Pipe::scale_stage(0));
        };
        if constexpr (Config::PairedTail) {
            // Twelve 48x48 warps cover rows 0..191. Two pairs split the two
            // remaining 32x144 strips, with nine MMA atoms per warp.
            if (threadIdx.x < Config::MainThreads)
                finish(cute::C<OColumnPartition::MainRows>{});
            else if (threadIdx.x < Config::MainThreads + 64)
                finish(cute::C<OColumnPartition::Left>{});
            else
                finish(cute::C<OColumnPartition::Right>{});
        } else {
            finish(cute::C<OColumnPartition::Full>{});
        }
    }
}

template <int Wm, int Wn, int Wk, int Wwm, int Wwn, int Ws,
          int Om, int On, int Ok, int Owm, int Own, int Os, int Threads, int WvGroupRows, int OGroupRows,
          bool SplitWvTail, bool SplitOTail, int PrefetchMask, bool RowFringe,
          int QuantRowThreads = 128, bool PackedAmax = false,
          int OWideN = 0, int OWideWarpM = 0, int OWideWarpN = 0, int OWideStride = 1, bool OSingleRow = false,
          bool RegisterWv = false, int FixedRows = 0, bool OverlapRows = false, bool ExtraWvWeightStage = false,
          int OWideBlockM = 0, bool OWideLast = false, bool StaggerO = false, bool PrefetchRegisterO = false,
          bool SplitRows = false, int PrefillAlignment = 0>
CUTLASS_DEVICE void run(int runtime_rows, const void* x, const float* x_scale,
        const void* wv, const float* wv_scale, const void* wo, const float* wo_scale,
        void* mid_bf16, void* mid_fp8, float* mid_scale, void* y, char* smem) {
    using Fp8 = cutlass::float_e4m3_t;
    using Bf16 = cutlass::bfloat16_t;
    // Keep the extent dynamic on the larger tiles to reduce register pressure.
    // FixedRows still proves which stores may omit the tail predicate.
    constexpr bool MixedO = FixedRows == 2048 || FixedRows == 4096;
    constexpr bool Prefill = PrefillAlignment != 0;
    constexpr bool ChainTiles = Prefill && !MixedO;
    constexpr bool FullGroups = ChainTiles && PrefillAlignment == OGroupRows * Om;
    static_assert(!ChainTiles || (Threads == 512 && WvGroupRows == 2 && OGroupRows == 16 &&
                                  SplitWvTail && SplitOTail));
    const int m = FixedRows == 0 || FixedRows == 256 || FixedRows == 512 || MixedO ? runtime_rows : FixedRows;
    constexpr bool RegisterSlabs = RegisterWv && (Om == 512 || SplitRows);
    constexpr bool Full256 = PrefetchRegisterO && FixedRows == 256;
    // When splitting the Wv prefix, use four stripes per panel at M=256 and two elsewhere.
    constexpr int Stripes = Wm == 256 ? 4 : 2;
    // At M=128, use 32 full-height Wv tiles and a single readiness counter.
    constexpr bool WholeColumns = PrefetchRegisterO && FixedRows == 128;
    constexpr int PrefixPanels = WholeColumns ? 0 : 8 / Stripes;
    constexpr int SuffixPanels = 32 - PrefixPanels;
    constexpr bool column_warps = (Wm == 224 || Wm == 256) && Wn == 256 &&
                                  (Om == 224 || Om == 256) && (On == 160 || OWideLast) && PrefetchMask == 0;
    constexpr int SlabRows = RegisterSlabs ? 2 * Om : 0;
    using Wv = FixedProjectionTile<SlabRows, ProjectionTile<Wm, Wn, Wk, Wwm, Wwn, Ws, RegisterSlabs,
                                   column_warps && !PrefetchRegisterO, false, ExtraWvWeightStage>>;
    constexpr bool kPartialOBlock = 32 * (Om / Owm) * (On / Own) < Threads;
    using O = FixedProjectionTile<MixedO ? FixedRows : SlabRows,
                                  ProjectionTile<Om, On, Ok, Owm, Own, Os, false, column_warps, kPartialOBlock>>;
    static_assert(Wv::ThreadNum == Threads);
    static_assert(kPartialOBlock ? !RowFringe && !SplitOTail && !(PrefetchMask & 2)
                                 : O::ThreadNum == Threads);
    static_assert(!RowFringe || (PrefetchMask == 3 && !SplitWvTail && !SplitOTail));
    static_assert(kGroupRank % Wn == 0 && kHidden % 16 == 0 && On % 16 == 0);

    auto* bf16 = static_cast<Bf16*>(mid_bf16);
    static_assert(!Prefill || (!RegisterWv && QuantRowThreads == 32 && Wm == 256 && Wn == 256 &&
                               (MixedO || (PrefetchMask == 3 && Om == 256 && On == 256))));
    constexpr int mid_stride = Prefill ? 2 * kMidRank : kMidRank;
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
    constexpr int first_row_tiles = kHidden / On - 1;
    const auto grid = sail::cooperative_groups::this_grid();
    constexpr bool small_tiles = Wm == 16 && Om == 16 && Wn == On && (On == 64 || On == 128);
    // Four row tiles leave 11 Wv panels in the last wave. The other
    // 17 CTAs quantize enough rows to leave at most one 39-CTA pass.
    constexpr bool OverlapQuant = SplitWvTail && PrefetchMask == 1 && Wn == 256 &&
                                  OWideN == 144 && WvGroupRows == 2;
    constexpr int kWave = 39;
    constexpr int kQuantRows = Threads / QuantRowThreads;
    // For 2K and 4K, all but the last Wv row pair are ready after 5 and 12 waves.
    constexpr int kPrefixWaves = MixedO ? FixedRows / Wm * (kMidRank / Wn) / kWave - 1 : 0;
    constexpr int kEarlyRows = MixedO ? FixedRows - 2 * Wm : (OverlapQuant ? 4 * Wm - kWave * kQuantRows : 0);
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
        if constexpr (OverlapQuant || MixedO || ChainTiles) {
            // Pair consecutive M tiles across all groups. The last tile can be unpaired.
            if constexpr (ChainTiles && !FullGroups) {
                if (task >= (wv_m_tiles & ~1) * kGroups * wv_n_tiles) {
                    group = (task / wv_n_tiles) % kGroups;
                    m_tile = wv_m_tiles - 1;
                    n_tile = task % wv_n_tiles;
                    return;
                }
            }
            constexpr int pair_tiles = 2 * wv_n_tiles;
            group = (task / pair_tiles) % kGroups;
            m_tile = 2 * (task / (kGroups * pair_tiles)) + task % 2;
            n_tile = (task % pair_tiles) / 2;
            return;
        }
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
    using WvPipe = ProjectionPipeline<Wv, kInputRank, kGroupRank, kGroups * kInputRank, kMidRank, kGroups,
                                      false, PrefetchRegisterO || RegisterSlabs>;
    // The two release counters occupy separate 128-byte lines. The row-max
    // rendezvous separates their initialization from the first publication.
    uint32_t* ready = nullptr;
    if constexpr (PrefetchRegisterO) {
        static_assert(Wn == 256 && Wk == 128 && Wm == Om && OSingleRow);
        ready = reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(mid_bf16) + (Full256 ? 256 : m) * 32);
        if (cta == SuffixPanels && threadIdx.x < 2)
            ready[threadIdx.x * 32] = 0;
    }
    const auto register_o = [&](auto prefetch) {
        if constexpr (PrefetchRegisterO) {
            static_assert(RegisterWv && (Os == 4 || Os == 8) && OWideLast && On == 128 && (OWideN == 144 || OWideN == 160));
            static_assert(!SplitOTail && !(PrefetchMask & 2));
            constexpr bool Fetch = decltype(prefetch)::value;
            // At 256 rows shift the narrow B stages past the live Wv scale slot.
            using Narrow = ProjectionTile<Om, On, Ok, Owm, Own, Os, true, true, kPartialOBlock,
                                          false, false, false, Om == 256 ? 1024 : 0>;
            using Wide = ProjectionTile<OWideBlockM, OWideN, Ok, OWideWarpM, OWideWarpN, Os, true, true, true,
                                        false, false, Om == 256>;
            constexpr int FirstWide = 39 - (kHidden - 39 * On) / (OWideN - On);
            static_assert(FirstWide * On + (39 - FirstWide) * OWideN == kHidden);
            // For full-height producers, assign the wide O tiles to CTAs 23 through 30.
            const int worker = WholeColumns ? (cta + 8) % 39 : cta;
            const int column = worker * On + max(0, worker - FirstWide) * (OWideN - On);
            const auto project = [&](auto shape) {
                using Tile = FixedProjectionTile<FixedRows, decltype(shape)>;
                static_assert(Tile::ThreadNum <= Threads && WvPipe::template can_prefetch_o<Tile>());
                project_prefetched_register_o<Fetch, Tile, SuffixPanels, FixedRows == Tile::M>(
                    m, column, fp8, mid_scale, static_cast<const Fp8*>(wo), wo_scale, static_cast<Bf16*>(y), smem, ready);
            };
            if (worker >= FirstWide)
                project(Wide{});
            else
                project(Narrow{});
        }
    };
    // With two Wv slabs, one O tile finishes early and 39 remain.
    const auto slab_o_column = [&] {
        return (cta < first_row_tiles ? cta + 1 : cta - first_row_tiles) * On;
    };
    const auto prefetch_o_weight = [&] {
        if constexpr (RegisterSlabs && SplitRows) {
            // O's first B tile occupies [96,128) KiB. The last Wv stage
            // still needs its scales and row maxima starting at 128 KiB.
            static_assert(O::BOffset + On * Ok <= 2 * Wv::AStageBytes);
            const int slab_column = slab_o_column();
            using Pipe = ProjectionPipeline<O, kMidRank, On, kMidRank, kHidden, 1, true>;
            const typename Pipe::Tile tile{fp8, static_cast<const Fp8*>(wo) + int64_t(slab_column) * kMidRank,
                                           mid_scale, wo_scale + slab_column, static_cast<Bf16*>(y) + slab_column, 0, 0};
            Pipe pipe(m, smem);
            pipe.template prefill_o_operand<true>(pipe.operands(tile, m));
        }
    };
    if constexpr (RegisterSlabs) {
        static_assert(Wm == 256 && Wn == 256 && Ws == 4 && kInputRank / Wk == 32);
        static_assert(!SplitWvTail && !PrefetchRegisterO && PrefetchMask == 0);
        constexpr int producers = kGroups * wv_n_tiles;
        const bool active = cta < producers;
        const int group = active ? cta / wv_n_tiles : 0;
        const int column = active ? (cta % wv_n_tiles) * Wn : 0;
        WvPipe pipeline(m, smem);
        static_assert(producers == 32 && (SplitRows || On == 128) && Threads == 512);
        static_assert(SlabRows == (SplitRows ? 512 : 1024));
        // The sign bits of the packed, nonnegative row maxima signal readiness.
        // Clear them once. Let Wv run while the clears become visible to peers.
        auto* done = reinterpret_cast<uint32_t*>(mid_scale + m);
        auto* words = static_cast<uint4*>(mid_bf16);
        if constexpr (SplitRows) {
            constexpr int vectors = SlabRows / 8;
            if (active && threadIdx.x < vectors)
                words[cta * vectors + threadIdx.x] = make_uint4(0, 0, 0, 0);
        } else if (cta >= producers) {
            // The seven early O workers are free during the first Wv pass.
            for (int i = (cta - producers) * Threads + threadIdx.x; i < m * (producers / 8);
                 i += (kWave - producers) * Threads)
                words[i] = make_uint4(0, 0, 0, 0);
        }
        if (cta == producers && threadIdx.x < 2)
            done[threadIdx.x * 32] = 0;
        const auto first_wv_tile = [&] {
            return typename WvPipe::Tile{
                static_cast<const Fp8*>(x) + group * kInputRank,
                static_cast<const Fp8*>(wv) + group * kGroupRank * kInputRank,
                x_scale + group, wv_scale + group * kGroupRank,
                nullptr, 0, column};
        };
        constexpr int first_stage = SplitRows ? 1 : 0;
        if (active)
            pipeline.prefill(pipeline.operands(first_wv_tile(), m), first_stage);
        auto cleared = grid.barrier_arrive();
        #pragma unroll 1
        for (int row = 0; row < m; row += Wm) {
            if (row == Om) {
                // The first half is needed only by the early O workers here.
                // Producers can enter the second Wv without waiting for peers.
                if (active && threadIdx.x == 0)
                    tix::atomic_add_rel(done, 1u);
                if (!active) {
                    if (threadIdx.x == 0)
                        while (tix::ld_acq(done) < producers) {}
                    __syncthreads();
                    if constexpr (SplitRows) {
                        // Four idle CTAs finish one 256-column O tile in parallel with Wv.
                        using Early = ProjectionTile<256, 64, 128, 32, 32, 4>;
                        if (cta < producers + 4)
                            gemm_tile<Early, 256, 64, kMidRank, kHidden, kMidRank, kHidden, false, true>(
                                m, 0, cta - producers, fp8, mid_scale, static_cast<const Fp8*>(wo),
                                wo_scale, static_cast<Bf16*>(y), smem);
                    } else {
                        // At M=1024 all seven idle CTAs can finish 128 columns each.
                        gemm_tile<O, Om, On, kMidRank, kHidden, kMidRank, kHidden, false>(
                            m, 0, cta - producers, fp8, mid_scale, static_cast<const Fp8*>(wo),
                            wo_scale, static_cast<Bf16*>(y), smem);
                    }
                    prefetch_o_weight();
                    break;
                }
            }
            auto tile = first_wv_tile();
            tile.row = row;
            const int stage = (row / Wm + first_stage) % Ws;
            // The live scale stage is the only one unavailable during row quantization.
            auto prefetch = [&] {
                if (row == 0)
                    grid.barrier_wait(static_cast<decltype(cleared)&&>(cleared));
                if (active && row + Wm >= m)
                    prefetch_o_weight();
                if (!active || row + Wm >= m)
                    return;
                auto next = tile;
                next.row += Wm;
                pipeline.prefill(pipeline.operands(next, m), (stage + 1) % Ws);
            };
            pipeline.template register_row_quant<producers, true>(
                tile, m, active, cta, fp8, mid_scale, static_cast<uint16_t*>(mid_bf16), prefetch, stage);
            Wv::barrier();
        }

        if constexpr (!SplitRows) {
            static_assert(7 * On + 9 * 96 + 30 * 112 == kHidden && 8 * 144 + 31 * On == kHidden);
            // Publish the last two slabs. Pair the first and second O tile widths to
            // balance work per CTA, waiting only when the second half is needed.
            if (active && threadIdx.x == 0)
                tix::atomic_add_rel(done + 32, 1u);
            const auto project = [&](auto shape, int row, int col) {
                using Tile = FixedProjectionTile<SlabRows, decltype(shape)>;
                gemm_tile<Tile, Om, Tile::N, kMidRank, Tile::N, kMidRank, kHidden, false, true>(
                    m, row, 0, fp8, mid_scale, static_cast<const Fp8*>(wo) + int64_t(col) * kMidRank,
                    wo_scale + col, static_cast<Bf16*>(y) + col, smem);
            };
            // Give one of the early O workers a 96 + 144 column pair.
            // The other pairings are 112 + 128, with one 96 + 128 remainder.
            const int j = (cta + 1) % 39;
            if (j < 9)
                project(ProjectionTile<512, 96, 128, 32, 96, 3>{}, 0, 896 + j * 96);
            else
                project(ProjectionTile<512, 112, 128, 32, 112, 3>{}, 0, 1760 + (j - 9) * 112);
            if (threadIdx.x == 0)
                while (tix::ld_acq(done + 32) < producers) {}
            __syncthreads();
            if (j < 8)
                project(ProjectionTile<512, 144, 128, 32, 144, 3>{}, 1, j * 144);
            else
                project(O{}, 1, 1152 + (j - 8) * 128);
            return;
        }
    } else if constexpr (PrefetchRegisterO) {
        const auto project = [&](auto shape, int producer, int first_row, bool active) {
            using Pipe = ProjectionPipeline<FixedProjectionTile<FixedRows, decltype(shape)>, kInputRank, kGroupRank,
                                            kGroups * kInputRank, kMidRank, kGroups, false, true, (decltype(shape)::M != Wm)>;
            const int group = active ? producer / wv_n_tiles : 0;
            const typename Pipe::Tile tile{
                static_cast<const Fp8*>(x) + group * kInputRank,
                static_cast<const Fp8*>(wv) + group * kGroupRank * kInputRank,
                x_scale + group, wv_scale + group * kGroupRank,
                nullptr, first_row, active ? producer % wv_n_tiles * Wn : 0};
            Pipe pipe(m, smem);
            pipe.template register_row_quant<32, FixedRows == Wm>(
                tile, m, active, producer, fp8, mid_scale, static_cast<uint16_t*>(mid_bf16),
                [&] { register_o(cute::true_type{}); });
        };
        if constexpr (WholeColumns) {
            project(Wv{}, cta, 0, cta < 32);
        } else if (cta >= 31) {
            constexpr int Rows = Wm / Stripes;
            constexpr bool TwoWarpRows = Wm == 128 || FixedRows == 192 || Wm == 320;
            constexpr int WarpRows = Wm == 96 ? 3 : (TwoWarpRows ? 2 : 1);
            constexpr int WarpCols = Threads / 32 / WarpRows;
            using Prefix = ProjectionTile<Rows, Wn, Wk, Rows / WarpRows, Wn / WarpCols, 4>;
            static_assert(Prefix::ThreadNum == Threads && Rows % 16 == 0);
            static_assert(PrefixPanels * Wn >= Os * Ok && Wm == Rows * Stripes);
            const int stripe = cta - 31;
            project(Prefix{}, stripe / Stripes, stripe % Stripes * Rows, true);
        } else {
            // Idle producers still participate in the row-max barrier and prefetch O.
            project(Wv{}, cta + PrefixPanels, 0, cta < SuffixPanels);
        }
    } else if constexpr (RegisterWv) {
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
        pipeline.template register_row_quant<kColumnTiles, FixedRows != 0 && FixedRows % Wm == 0>(
            tile, m, active, group * wv_n_tiles + int(column), fp8, mid_scale,
            static_cast<uint16_t*>(mid_bf16), [] {});
    } else if constexpr (RowFringe) {
        using WvOverlap = ProjectionTile<Wm, Wn, Wk, Wwm, Wwn, Ws, true>;
        using WvFringe = ProjectionTile<256, Wn, Wk, 256 * Wwm / Wm, Wwn, Ws>;
        static_assert(WvFringe::ThreadNum == Threads);
        project_with_row_fringe<WvOverlap, WvFringe, Wm, 256, Wn, kInputRank, kGroupRank,
            kGroups * kInputRank, kMidRank, kGroups, WvGroupRows>(
                m, static_cast<const Fp8*>(x), x_scale, static_cast<const Fp8*>(wv), wv_scale, bf16, smem);
    } else if constexpr (PrefetchMask & 1) {
        using PrefetchWv = FixedProjectionTile<MixedO ? FixedRows : 0,
                                               ProjectionTile<Wm, Wn, Wk, Wwm, Wwn, Ws, true>>;
        project_prefetched_tiles<PrefetchWv, Wm, Wn, kInputRank, kGroupRank,
            kGroups * kInputRank, kMidRank, kGroups, kPrefixWaves, PrefillAlignment>(m, wv_full_tiles, wv_coords,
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
        const auto project_half = [&] {
            int group;
            uint32_t m_tile, n_tile;
            wv_coords(wv_full_tiles + cta / 2, group, m_tile, n_tile);
            const int channel = group * kGroupRank + n_tile * Wn;
            gemm_tile<WvHalf, Wm, HalfN, kInputRank, Wn, kGroups * kInputRank, kMidRank, true>(
                m, m_tile, cta % 2, static_cast<const Fp8*>(x) + group * kInputRank, x_scale + group,
                static_cast<const Fp8*>(wv) + channel * kInputRank, wv_scale + channel,
                bf16 + channel, smem);
        };
        if constexpr (OverlapQuant) {
            constexpr int tail_ctas = (4 * kGroups * wv_n_tiles % kWave) * 2;
            static_assert(tail_ctas == 22 && kQuantRows == 16 && QuantRowThreads == 32 && PackedAmax);
            static_assert(kEarlyRows > 0 && kEarlyRows <= 2 * Wm);
            // Publish the full tiles, then let the tail producers run before waiting.
            auto done = grid.barrier_arrive();
            if (cta < tail_ctas)
                project_half();
            grid.barrier_wait(static_cast<decltype(done)&&>(done));
            if (cta >= tail_ctas) {
                for (int row = (cta - tail_ctas) * kQuantRows; row < kEarlyRows;
                     row += (kWave - tail_ctas) * kQuantRows)
                    quantize_rows<Threads, QuantRowThreads, PackedAmax>(row, kEarlyRows, bf16, fp8, mid_scale, smem);
            }
        } else if (cta < (wv_tiles - wv_full_tiles) * 2) {
            project_half();
        }
    }
    const auto full_row_o = [&](auto prefetch, int row) {
        constexpr bool Prefetch = decltype(prefetch)::value;
        constexpr bool FullRows = FixedRows == 384;
        const int pos = (cta + row / 384 * 11) % kWave;
        const int column = pos * 128 + max(0, pos - 31) * 16;
        const auto project = [&](auto width) {
            project_full_row_o<Prefetch, decltype(width)::value, FullRows>(
                min(m - row, 384), column, fp8 + row * kMidRank, mid_scale + row, static_cast<const Fp8*>(wo),
                wo_scale, static_cast<Bf16*>(y) + row * kHidden, smem);
        };
        if (pos < 31)
            project(cute::Int<128>{});
        else
            project(cute::Int<144>{});
    };
    if constexpr (StaggerO && RegisterWv)
        full_row_o(cute::true_type{}, 0);
    if constexpr (!RegisterWv) {
        int early_rows = kEarlyRows;
        if constexpr (MixedO || ChainTiles) {
            constexpr int panels = kMidRank / Wn;
            const int tail = ((MixedO ? FixedRows / Wm : wv_m_tiles) * panels) % kWave;
            const int busy = SplitWvTail && tail * 2 <= kWave ? 2 * tail : tail;
            if constexpr (MixedO) {
                // The fixed plans publish all but the last pair of Wv tiles.
                static_assert(Om == 512 && FixedRows % Om == 0 && !SplitWvTail && PrefetchMask == 1);
                static_assert(kPrefixWaves * kWave >= kEarlyRows / Wm * panels);
                static_assert(FixedRows - kEarlyRows <= kWave * kQuantRows && kEarlyRows % kQuantRows == 0);
            } else {
                // With 9 or 10 row tiles, at most 23 idle CTAs share 1536 ready rows.
                // At 11 or more, at least 2048 rows are ready for three batches per CTA.
                early_rows = busy ? (kWave - busy) * 3 * kQuantRows : 0;
            }
            if (cta >= busy) {
                #pragma unroll 1
                for (int row = (cta - busy) * kQuantRows; row < early_rows; row += (kWave - busy) * kQuantRows)
                    quantize_rows<Threads, QuantRowThreads, PackedAmax, mid_stride, Prefill>(
                        row, early_rows, bf16, fp8, mid_scale, smem);
            }
        }
        grid.sync();
        if constexpr (SplitRows) {
            // Divide the actual rows among resident CTAs, including a partial second tile.
            constexpr int kCtas = 39;
            constexpr int kRows = 2 * Om;
            static_assert((kRows + kCtas - 1) / kCtas <= kQuantRows);
            const int first = cta * m / kCtas;
            const int last = (cta + 1) * m / kCtas;
            quantize_rows<Threads, QuantRowThreads, PackedAmax>(first, last, bf16, fp8, mid_scale, smem);
        } else if constexpr (ChainTiles) {
            // Align the start of the last pass so only its final warp batch can be short.
            constexpr bool FullTiles = PrefillAlignment >= Wm;
            const int end = FullTiles ? m : (m + kQuantRows - 1) / kQuantRows * kQuantRows;
            const int first = end - kQuantRows * kWave;
            for (int row = early_rows + cta * kQuantRows; row < first; row += ctas * kQuantRows)
                quantize_rows<Threads, 32, true, mid_stride, true>(row, first, bf16, fp8, mid_scale, smem);

            // The last quantization pass uses registers only. Fill the three O
            // weight stages now, and load activations after every row is ready.
            using StartTile = ProjectionTile<Om, On, Ok, Owm, Own, Os, true>;
            using StartO = ProjectionPipeline<StartTile, kMidRank, kHidden, mid_stride, kHidden, 1,
                                              false, false, false, PrefillAlignment, true>;
            StartO prefetch(m, smem);
            // Match the scheduler even when M is shorter than a single O group.
            const int first_group = FullGroups ? OGroupRows : min(OGroupRows, wv_m_tiles);
            const typename StartO::Tile tile{fp8, static_cast<const Fp8*>(wo), mid_scale, wo_scale,
                                             static_cast<Bf16*>(y), (cta % first_group) * Om, (cta / first_group) * On};
            prefetch.template prefill_o_operand<true>(prefetch.operands(tile, m));
            #pragma unroll 1
            for (int row = first + cta * kQuantRows; row < m; row += ctas * kQuantRows)
                quantize_rows<Threads, 32, true, mid_stride, FullTiles>(row, m, bf16, fp8, mid_scale, smem);
        } else {
            for (int row = early_rows + cta * kQuantRows; row < m; row += ctas * kQuantRows)
                quantize_rows<Threads, QuantRowThreads, PackedAmax, mid_stride, Prefill>(row, m, bf16, fp8, mid_scale, smem);
        }
    }
    if constexpr (PrefetchRegisterO) {
        if (cta < SuffixPanels || (!WholeColumns && cta >= 31)) {
            __syncthreads();
            if (threadIdx.x == 0)
                tix::atomic_add_rel(ready + (WholeColumns || cta >= 31 ? 0 : 32), 1u);
        }
    } else if constexpr (SplitRows && RegisterSlabs) {
        auto* done = reinterpret_cast<uint32_t*>(mid_scale + m);
        if (cta < 32 && threadIdx.x == 0)
            tix::atomic_add_rel(done + 32, 1u);
        // Wait for exactly the half this O tile reads.
        if (threadIdx.x == 0)
            while (tix::ld_acq(done + (cta < first_row_tiles ? 0 : 32)) < 32) {}
        __syncthreads();
    } else {
        if constexpr (ChainTiles)
            cute::cp_async_wait<0>();
        grid.sync();
    }

    if constexpr (PrefetchRegisterO) {
        register_o(cute::false_type{});
        return;
    } else if constexpr (StaggerO) {
        static_assert(Om == 384 && On == 128 && OWideN == 144 && Os == 3 && Threads == 512);
        if constexpr (RegisterWv) {
            full_row_o(cute::false_type{}, 0);
        } else {
            for (int row = 0; row < m; row += Om) {
                full_row_o(cute::true_type{}, row);
                full_row_o(cute::false_type{}, row);
                __syncthreads();
            }
        }
        return;
    } else if constexpr (SplitRows && RegisterSlabs) {
        // The first of 40 equal O tiles is already done. The other 39 fit in one wave.
        static_assert(FixedRows == 512 && Om == 256 && On == 256 && kHidden / On == 20);
        const int row = cta < first_row_tiles ? 0 : 1;
        const int col = slab_o_column();
        gemm_tile<O, Om, On, kMidRank, On, kMidRank, kHidden, false, true>(
            m, row, 0, fp8, mid_scale, static_cast<const Fp8*>(wo) + int64_t(col) * kMidRank,
            wo_scale + col, static_cast<Bf16*>(y) + col, smem);
        return;
    } else if constexpr (SplitRows) {
        static_assert(Om == 256 && On == 256 && OWideN == 272 && OWideWarpM == 64 && OWideWarpN == 80 && Threads == 512);
        // The wide tile's overlapping warp layout is handled by WideCol0 through WideCol3.
        using WideO = ProjectionTile<Om, OWideN, Ok, 16, OWideN, Os, false, true, true>;
        project_o_two_row_tiles<O, WideO>(
            m, fp8, mid_scale, static_cast<const Fp8*>(wo), wo_scale, static_cast<Bf16*>(y), smem);
        return;
    } else if constexpr (MixedO) {
        // Per 512 rows, eight 144-column tiles and one 128-column tile cover
        // the first 1280 channels. Pair adjacent CTAs on the same 256-column
        // weight panel for the rest. Rotate the wide tiles between waves.
        using Wide = FixedProjectionTile<FixedRows, ProjectionTile<512, 144, 128, 32, 144, 3>>;
        using Square = FixedProjectionTile<FixedRows, ProjectionTile<256, 256, 128, 64, 64, 3>>;
        static_assert(Om == 512 && On == 128 && 8 * Wide::N + On + 15 * Square::N == kHidden);
        static_assert(Wide::ThreadNum == Threads && Square::ThreadNum == Threads && kWave == 9 + 2 * 15);
        #pragma unroll 2
        for (int wave = 0; wave < FixedRows / Om; ++wave) {
            const int slot = (cta + wave * 31) % kWave;
            const auto project = [&](auto shape, int row, int channel) {
                using Tile = decltype(shape);
                gemm_tile<Tile, Tile::M, Tile::N, kMidRank, Tile::N, mid_stride, kHidden, false, Tile::M == 256, true>(
                    m, row, 0, fp8, mid_scale, static_cast<const Fp8*>(wo) + int64_t(channel) * kMidRank,
                    wo_scale + channel, static_cast<Bf16*>(y) + channel, smem);
            };
            if (slot < 8)
                project(Wide{}, wave, slot * Wide::N);
            else if (slot == 8)
                project(O{}, wave, 8 * Wide::N);
            else
                project(Square{}, wave * 2 + (slot - 9) % 2, 1280 + (slot - 9) / 2 * Square::N);
        }
        return;
    } else if constexpr (OWideN != 0) {
        static_assert(!SplitOTail && !(PrefetchMask & 2));
        constexpr int WideM = OWideBlockM != 0 ? OWideBlockM : Om;
        constexpr int wide_threads = 32 * (WideM / OWideWarpM) * (OWideN / OWideWarpN);
        static_assert(wide_threads <= Threads);
        using WideO = ProjectionTile<WideM, OWideN, Ok, OWideWarpM, OWideWarpN, Os,
                                     false, OWideLast, wide_threads < Threads>;
        constexpr int row_shift = !OSingleRow && (PrefetchMask & 1) ? (OverlapQuant ? 19 : 11) : 0;
        project_balanced_o<O, WideO, OWideStride, OSingleRow, Threads, OWideLast, row_shift>(m, fp8, mid_scale,
            static_cast<const Fp8*>(wo), wo_scale, static_cast<Bf16*>(y), smem);
        return;
    }

    // O is the last phase, so inactive warps may leave before its counted barriers.
    if constexpr (kPartialOBlock) {
        if (threadIdx.x >= O::ThreadNum)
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
            if constexpr (FullGroups) {
                constexpr int columns = kHidden / On;
                mi = task / (OGroupRows * columns) * OGroupRows + task % OGroupRows;
                ni = task / OGroupRows % columns;
            } else {
                scheduler.get_swizzled_block_idx(scheduler.num_aligned_m_blocks, task, mi, ni);
            }
        };
        project_prefetched_tiles<PrefetchO, Om, On, kMidRank, kHidden, mid_stride, kHidden, 1,
                                 0, PrefillAlignment>(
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
            gemm_tile<OHalf, Om, HalfN, kMidRank, On, mid_stride, kHidden, false>(
                m, o_m_tile, cta % 2, fp8, mid_scale,
                weight_o + int64_t(channel) * kMidRank, wo_scale + channel, out + channel, smem);
        }
    }

}

} // namespace deep_gemm::v41f_projection
