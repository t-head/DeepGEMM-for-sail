#pragma once

#include <deep_gemm/impls/bf16_linear_pipeline.cuh>

namespace deep_gemm {

using Bf16ForwardTag = cutlass::platform::integral_constant<GemmType, GemmType::Normal>;
constexpr bool kWideStrip = kShortN == 384 && (kLinearTailRows == 160 || kLinearTailRows == 192);
constexpr bool kPackedColumn = kColumnRows == 160;
using ForwardKernel = LinearTile<256, 256, 64, 64, 64, 64, 4, true, true, true, true,
    Bf16ForwardTag, cutlass::bfloat16_t, 1, false, false, false, false, false, 2,
    kLinearBias || kPackedColumn || kLinearTailRows == 384 || kWideStrip ? 4 : 2>;

// Smaller output tiles for the last wave of a projection.
template <int Rows, int Cols = 256, int WM = 0, int WN = 0, int Stages = 0, bool Merged = false>
static __device__ __forceinline__ void forward_tail_tile(
        const ForwardKernel::CommonParams& p, char* smem, int m, int n,
        const cutlass::bfloat16_t* bias) {
    constexpr bool single_wave = Stages > 0;
    constexpr int warp_m = single_wave ? WM : Cols == 384 ? 32 : Rows >= 96 ? Rows / 2 : 16;
    constexpr int warp_n = single_wave ? WN : Cols == 384 ? 96 : Rows >= 96 ? 32 : 64;
    constexpr int stages = single_wave ? Stages : Rows >= 96 ? 4 : 6;
    using Tail = LinearTile<Rows, Cols, 64, warp_m, warp_n, 64, stages, true, false, !single_wave || kLinearN % Cols == 0, true,
        Bf16ForwardTag, cutlass::bfloat16_t, 1, false, false, false, false, false, 2, single_wave && (Merged || Rows < 400) ? 1 : warp_m / 16>;
    using Loop = typename Tail::Mainloop;
    using Epilogue = typename Tail::Epilogue;
    constexpr int warps_n = Cols / warp_n;
    const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    // Inactive warps still join the pipeline barriers.
    constexpr int used = Rows / warp_m * warps_n;
    const int row = Merged && warp >= used ? 0 : warp / warps_n, col = warp % warps_n;
    typename Loop::Params q{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
    typename Tail::Accumulator acc = {};
    constexpr bool short_panel = kShortM && kLinearBias && kLinearN == 5120 &&
                                 ((Cols == 160 && Rows >= 288) || (Cols == 288 && Rows == 192));
    constexpr bool full_groups = short_panel || (kPackedColumn && (Rows == 288 || Rows == 160));
    constexpr auto order = short_panel && Rows != 336 ? mainloop::CopyOrder::PairedPanels
                                                     : mainloop::CopyOrder::Default;
    Loop::template run<full_groups, short_panel && Rows == 288, order>(q, smem, warp, row, col, 0, m, n, acc);
    if (Merged && warp >= used) return;
    if constexpr (kLinearBias) {
        typename Epilogue::BiasPairs pairs;
        if constexpr (kLinearN % Cols == 0) {
            Epilogue::load_row_bias(bias, n, col, lane, pairs);
        } else {
            // The last panel only stores complete 16-column fragments.
            static_assert(kLinearN % 16 == 0);
            using Part = epilogue::Epilogue<cutlass::bfloat16_t, typename Epilogue::CLayout, 16, 16, true, true>;
            #pragma unroll
            for (int j = 0; j < warp_n / 16; ++j) {
                const int base = n + col * warp_n + j * 16;
                typename Part::BiasPairs pair;
                Part::load_row_bias(bias, min(base, kLinearN - 16), 0, lane, pair);
                pairs[j][0] = pair[0][0];
                pairs[j][1] = pair[0][1];
            }
        }
        Epilogue::add_row_bias(pairs, acc);
    }
    Epilogue::template store_with_c<false>(m, n, row, col, lane, p.ptr_D, p.N, p.M, p.N, acc);
}

// Match a half-height M tail to twice as many columns. Start with the
// CTAs that finished the last full-height wave one tile early.
static __device__ __forceinline__ void forward_row_tail(
        const ForwardKernel::CommonParams& p, const cutlass::bfloat16_t* bias, char* smem, int head) {
    using Tail = LinearTile<128, 512, 64, 64, 64, 64, 3, true, false, true, true,
        Bf16ForwardTag, cutlass::bfloat16_t, 1, false, false, false, false, false, 2, 4>;
    using Loop = Tail::Mainloop;
    using Epilogue = Tail::Epilogue;
    const int start = (head / 256) * (p.N / 256) % gridDim.x;
    const int first = (blockIdx.x + gridDim.x - start) % gridDim.x;
    if constexpr (kShortN == 320) {
        const int col = first * kShortN;
        if (col < kLinearN)
            forward_tail_tile<128, 320, 32, 80, 4>(p, smem, head, col, bias);
        return;
    }
    // On the 39-CU grid, use 512 columns only when pairing lets the row fit
    // alongside the remaining full-height tiles.
    constexpr int columns = kLinearN / 256;
    if constexpr (columns <= 39 && columns % 2 == 0) {
        if (start + columns <= gridDim.x || start + columns / 2 > gridDim.x) {
            if (first < columns)
                forward_tail_tile<128>(p, smem, head, first * 256, bias);
            return;
        }
    }
    const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    Loop::Params q{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
    // Use smaller panels if the remaining columns fit in a single wave.
    constexpr bool wide = !kLinearBias && kLinearN >= 16384;
    const int available = gridDim.x - start;
    const int left = p.N - available * 512;
    const bool narrow = wide && left > 0 && left % 384 == 0 && left / 384 <= gridDim.x;
    constexpr bool medium = kLinearN > 39 * 256 && kLinearN < 16384 && kLinearN % 512 == 0;
    const bool split = medium && left > 0 && left / 256 <= gridDim.x;
    const int panels = (narrow || split) ? available : p.N / 512;
    for (int j = first; j < panels; j += gridDim.x) {
        const int n = j * 512;
        Tail::Accumulator acc = {};
        Loop::run(q, smem, warp, warp / 8, warp % 8, 0, head, n, acc);
        if constexpr (kLinearBias) {
            Epilogue::BiasPairs pairs;
            Epilogue::load_row_bias(bias, n, warp % 8, lane, pairs);
            Epilogue::add_row_bias(pairs, acc);
        }
        Epilogue::store_bf16_vector(head, n, warp / 8, warp % 8, lane, p.ptr_D, p.N, p.M, acc);
    }
    if constexpr (medium) {
        if (split && first < left / 256)
            forward_tail_tile<128>(p, smem, head, available * 512 + first * 256, bias);
    } else if constexpr (wide) {
        if (narrow && first < left / 384)
            forward_tail_tile<128, 384>(p, smem, head, available * 512 + first * 384, bias);
    }
}

constexpr int kLinearThreads = kShortM ? (kShortM / (kShortWM ? kShortWM : 1)) *
    (kShortN / (kShortWN ? kShortWN : 1)) * 32 : 512;
extern "C" __global__ __launch_bounds__(kLinearThreads, 1)
void bf16_deep_gemm_cute_free_linear_forward(ForwardKernel::CommonParams p, const cutlass::bfloat16_t* bias) {
    extern __shared__ char smem[];
    p.N = p.ldd = p.scheduler.shape_n = kLinearN;
    if constexpr (kShortM == 64 && (kLinearN == 5120 || kLinearN == 5376)) {
        constexpr int width = kShortN ? kShortN : 128;
        linear_split_k<true, width, kShortWN ? kShortWN : 64,
                       kShortStages ? kShortStages : 4, kLinearN % width == 0>(p, smem);
        return;
    } else if constexpr (kShortM) {
        constexpr int panels = (kLinearN + kShortN - 1) / (kShortN ? kShortN : 256);
        forward_tail_tile<kShortM, kShortN, kShortWM, kShortWN, kShortStages>(
            p, smem, blockIdx.x / panels * kShortM, blockIdx.x % panels * kShortN, bias);
        return;
    }
    constexpr bool interleave = kLinearBias || kLinearN <= 8192;
    const int rows = p.M % 256;
    if constexpr (kTailParts || kColumnRows) {
        constexpr bool repack = kLinearTailRows == 288 && kColumnRows;
        if constexpr (repack) p.scheduler.shape_m = p.M - rows - 256;
        constexpr int parts = kTailParts ? kTailParts : 4;
        constexpr int h = 512 / parts, w = 128;
        constexpr auto order = kLinearN % 512 == 0 || kPackedColumn ? mainloop::CopyOrder::SplitWeight
                                                  : mainloop::CopyOrder::Default;
        ColumnPairScheduler scheduler(p.scheduler);
        const int tail = scheduler.num_blocks % gridDim.x;
        scheduler.num_blocks -= tail;
        LinearPipeline<ForwardKernel, kLinearBias, true, false, true, interleave, kOddStageWarp, order>::run(
            p, bias, smem, scheduler);
        if constexpr (repack) {
            // Extend the unpaired column into the preceding partial wave.
            constexpr int prefix = (kLinearN - 256) / 160;
            const int id = blockIdx.x;
            if (id < prefix)
                forward_tail_tile<288, 160, 96, 32, 4, true>(p, smem, p.scheduler.shape_m, id * 160, nullptr);
            else {
                const int row = p.scheduler.shape_m - tail * 256 + (id - prefix) * kColumnRows;
                if (row < p.M)
                    forward_tail_tile<kColumnRows, 256, kColumnRows / 2, 32, kPackedColumn ? 4 : 3>(
                        p, smem, row, kLinearN - 256, nullptr);
            }
            return;
        } else if constexpr (kColumnRows) {
            // ColumnPairScheduler visits the penultimate pair in alternating order.
            constexpr int rows_per_tile = kColumnRows ? kColumnRows : 192;
            constexpr int panels = kLinearN / 256;
            const int height = p.M / 256;
            const int left = (tail - height) / 2;
            const int right = tail - height - left;
            const int a = (left * 256 + rows_per_tile - 1) / rows_per_tile;
            const int b = (right * 256 + rows_per_tile - 1) / rows_per_tile;
            const int id = blockIdx.x;
            const int col = id < a ? panels - 3 : id < a + b ? panels - 2 : panels - 1;
            const int count = id < a ? left : id < a + b ? right : height;
            const int offset = id < a ? id : id < a + b ? id - a : id - a - b;
            const int row = p.M - count * 256 + offset * rows_per_tile;
            if (row < p.M)
                forward_tail_tile<rows_per_tile, 256, rows_per_tile / 2, 32, rows_per_tile == 96 ? 5 : 4>(
                    p, smem, row, col * 256, bias);
            return;
        }
        if (blockIdx.x >= parts * tail) return;
        uint32_t mb, nb;
        scheduler.locate(scheduler.num_blocks + blockIdx.x / parts, mb, nb);
        const int part = blockIdx.x % parts;
        const int row = mb * 256 + part % (256 / h) * h;
        const int col = nb * 256 + part / (256 / h) * w;
        if (row < p.M)
            forward_tail_tile<h, w, h == 32 ? 16 : 32, h == 128 ? 32 : 16, h == 128 ? 4 : 6>(
                p, smem, row, col, bias);
        return;
    }
    if constexpr (kLinearTailRows >= 288 || kWideStrip) {
        constexpr int width = kShortN ? kShortN : 192;
        constexpr int panels = (kLinearN + width - 1) / width;
        constexpr auto order = kLinearN % 512 == 0 || kLinearTailRows == 384 || kWideStrip
            ? mainloop::CopyOrder::SplitWeight : mainloop::CopyOrder::Default;
        p.scheduler.shape_m = p.M - rows - (kWideStrip ? 0 : 256);
        ColumnPairScheduler scheduler(p.scheduler);
        const int start = scheduler.num_blocks % gridDim.x;
        LinearPipeline<ForwardKernel, kLinearBias, true, false, true, interleave, kOddStageWarp, order>::run(
            p, bias, smem, scheduler);
        for (int i = (blockIdx.x + gridDim.x - start) % gridDim.x; i < panels; i += gridDim.x) {
            if constexpr (kWideStrip)
                forward_tail_tile<kLinearTailRows, 384, kLinearTailRows / 2, 48, 3, true>(
                    p, smem, p.scheduler.shape_m, i * width, bias);
            else if constexpr (kLinearTailRows == 384 && width == 192)
                forward_tail_tile<384, 192, 96, 48, 3, true>(p, smem, p.scheduler.shape_m, i * width, bias);
            else if constexpr (kLinearTailRows == 336)
                forward_tail_tile<336, 160, 112, 32, 4, true>(p, smem, p.scheduler.shape_m, i * width, bias);
            else if constexpr (kLinearTailRows == 384)
                forward_tail_tile<384, 160, 128, 32, 3, true>(p, smem, p.scheduler.shape_m, i * width, bias);
            else if constexpr (kLinearTailRows == 288)
                forward_tail_tile<288, 160, 96, 32, 4, true>(p, smem, p.scheduler.shape_m, i * width, bias);
            else
                forward_tail_tile<320, width, 80, width / 4, width == 256 ? 3 : 4>(
                    p, smem, p.scheduler.shape_m, i * width, bias);
        }
        return;
    }
    // A single 256-column panel can use the packed tail even when it has no partner.
    constexpr int panels = kLinearN / 256;
    const int full_tail = (p.M / 256 * panels) % gridDim.x;
    const bool odd_pack = panels % 2 && 2 * full_tail + panels <= gridDim.x;
    // A short odd row can use the idle CTAs instead of starting another wave.
    const int idle = gridDim.x - full_tail;
    const bool short_row = panels % 2 && panels <= 39 && rows > 0 && rows <= 64 &&
                           idle < panels && 2 * panels <= 3 * idle;
    constexpr bool thirds = kLinearTailRows == 96;
    constexpr bool pack_stripe = kLinearTailRows == 192;
    const bool half_tail = pack_stripe ||
        (!thirds && (panels % 2 == 0 || odd_pack || short_row) && rows > 0 && rows <= 128);
    if (half_tail)
        p.scheduler.shape_m = p.M - rows;
    // Split each tile in a sparse final wave across two or four CTAs.
    ColumnPairScheduler scheduler(p.scheduler);
    const uint32_t tail = scheduler.num_blocks % gridDim.x;
    const bool split = !half_tail && tail * 2 <= gridDim.x;
    // A partial row can share the last wave with split full tiles.
    const bool pack = half_tail && (odd_pack || (kLinearBias && 2 * tail + panels <= gridDim.x));
    // Repartition the last column pair (or one unpaired column) into 192-row tiles.
    constexpr int cols = panels % 2 ? 1 : 2;
    constexpr bool narrow = kLinearN == 5120 || kLinearN == 5376;
    const int height = (p.M + 255) / 256;
    const bool stripe = narrow && !half_tail && tail >= 20 && tail <= 28 && tail <= cols * height;
    if (thirds || split || pack || stripe || pack_stripe) scheduler.num_blocks -= tail;
    constexpr auto order = kLinearN % 512 == 0 ? mainloop::CopyOrder::SplitWeight
                                              : mainloop::CopyOrder::Default;
    LinearPipeline<ForwardKernel, kLinearBias, true, false, true, interleave, kOddStageWarp, order>::run(
        p, bias, smem, scheduler);
    if constexpr (thirds) {
        if (blockIdx.x >= 3 * tail) return;
        uint32_t mb, nb;
        scheduler.locate(scheduler.num_blocks + blockIdx.x / 3, mb, nb);
        const int part = blockIdx.x % 3;
        const int m = mb * 256 + part * 96;
        if (m >= p.M) return;
        if (part < 2)
            forward_tail_tile<96>(p, smem, m, nb * 256, bias);
        else
            forward_tail_tile<64>(p, smem, m, nb * 256, bias);
    } else if constexpr (pack_stripe) {
        const int panel = blockIdx.x;
        if (panel < panels - 1) {
            forward_tail_tile<128>(p, smem, p.M - rows, panel * 256, bias);
        } else {
            // The last panel includes the remaining full tiles and the partial row.
            const int row = (height - 1 - full_tail) * 256 + (panel - panels + 1) * 192;
            if (row < p.M)
                forward_tail_tile<192>(p, smem, row, (panels - 1) * 256, bias);
        }
    } else if (stripe) {
        const int col = blockIdx.x % cols;
        const int first = height - (tail + col) / cols;
        const int row = first * 256 + (blockIdx.x / cols) * 192;
        if (row < p.M)
            forward_tail_tile<192>(p, smem, row, (panels - cols + col) * 256, bias);
    } else if (pack && blockIdx.x >= 2 * tail) {
        constexpr int width = kShortN == 192 ? 192 : 256;
        const int n = (blockIdx.x - 2 * tail) * width;
        if (n < kLinearN) {
            if constexpr (width == 192)
                forward_tail_tile<64, 192, 16, 48, 6>(p, smem, p.M - rows, n, bias);
            else
                forward_tail_tile<128>(p, smem, p.M - rows, n, bias);
        }
    } else if (short_row) {
        for (int i = int(blockIdx.x) - full_tail; i >= 0 && i < panels; i += idle)
            forward_tail_tile<64>(p, smem, p.M - rows, i * 256, bias);
    } else if (half_tail && !pack) {
        if constexpr (kLinearTailRows == 64) {
            const int first = (blockIdx.x + gridDim.x - full_tail) % gridDim.x;
            for (int i = first; i < panels; i += gridDim.x)
                forward_tail_tile<64>(p, smem, p.M - rows, i * 256, bias);
        } else {
            forward_row_tail(p, bias, smem, p.M - rows);
        }
    } else if (split && tail * 4 <= gridDim.x) {
        if (blockIdx.x >= 4 * tail) return;
        uint32_t mb, nb;
        scheduler.locate(scheduler.num_blocks + blockIdx.x / 4, mb, nb);
        const int m = mb * 256 + (blockIdx.x % 4) * 64;
        if (m < p.M)
            forward_tail_tile<64>(p, smem, m, nb * 256, bias);
    } else if ((split || pack) && blockIdx.x < 2 * tail) {
        uint32_t mb, nb;
        scheduler.locate(scheduler.num_blocks + blockIdx.x / 2, mb, nb);
        const int m = mb * 256 + (blockIdx.x % 2) * 128;
        if (m < p.M)
            forward_tail_tile<128>(p, smem, m, nb * 256, bias);
    }
}

}  // namespace deep_gemm
