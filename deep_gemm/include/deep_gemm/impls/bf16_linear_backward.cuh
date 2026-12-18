#pragma once

#include <deep_gemm/impls/bf16_linear_pipeline.cuh>

namespace deep_gemm {

// The two wide contractions favor different weight reuse in dX.
constexpr bool kPairColumns = kInputWidth == 14336 && kOutputWidth == 5376;
constexpr bool kPairLoads = kInputWidth == 13824 && kOutputWidth == 5120;

// CTAs with an extra dW tile finish dW later and receive fewer dX tiles.
struct DgradScheduler : ColumnPairScheduler {
    uint32_t uniform_waves;
    uint32_t busy_ctas;

    __device__ DgradScheduler(Params const& p, uint32_t waves, uint32_t busy)
        : ColumnPairScheduler(p), uniform_waves(waves), busy_ctas(busy) {}

    // Map four consecutive warps to a 2x2 dX sub-tile for expanding projections.
    static __device__ __forceinline__ int map_warp(int id) {
        if constexpr (kWgradGroup > 1)
            return (id & 6) | ((id & 1) << 3) | ((id & 8) >> 3);
        if constexpr (kLinearExpansion || kOutputWidth > kInputWidth)
            return (id & 9) | ((id & 2) << 1) | ((id & 4) >> 1);
        return id;
    }

    template <class T>
    static __device__ __forceinline__ T split_lead(T rows) {
        if constexpr (kLinearExpansion) return kScaledLead ? rows / kOutputWidth : 0;
        return kScaledLead ? (rows + kOutputWidth / 2) / kOutputWidth : 1;
    }

    __device__ bool fetch_next_work(uint32_t& mb, uint32_t& nb) {
        const uint32_t wave = current_iter++;
        uint32_t idx;
        constexpr int extra = (kInputWidth / 256) * (kOutputWidth / 256) % 39;
        if constexpr (kInputWidth >= kOutputWidth || (kLinearExpansion && kOutputWidth < 16384) ||
                      (!kLinearExpansion && extra > 19)) {
            // One extra dW tile costs roughly M/N dX tiles. Start the light CTAs first.
            constexpr uint32_t rounding = kLinearExpansion ? 0 : kOutputWidth - 1;
            const uint32_t lead = (kSplitWave || kSplitRow) && !kLinearExpansion ? split_lead(params.shape_m)
                                  : (params.shape_m + rounding) / kOutputWidth;
            const uint32_t light = gridDim.x - busy_ctas;
            const uint32_t phase = wave + (blockIdx.x < busy_ctas ? lead : 0);
            idx = phase < lead ? phase * light + blockIdx.x - busy_ctas
                               : phase * gridDim.x - lead * busy_ctas + blockIdx.x;
        } else {
            idx = wave * gridDim.x + blockIdx.x;
            if (wave >= uniform_waves) {
                if (blockIdx.x < busy_ctas) return false;
                idx -= (wave - uniform_waves + 1) * busy_ctas;
            }
        }
        if (idx >= num_blocks) return false;
        decode(idx, mb, nb);
        return true;
    }

    __device__ __forceinline__ void decode(uint32_t idx, uint32_t& mb, uint32_t& nb) {
        if constexpr (kPairColumns || (kWgradGroup == 1 && 3 * kInputWidth == 4 * kOutputWidth))
            locate(idx, mb, nb);
        else
            get_swizzled_block_idx(num_aligned_m_blocks, idx, mb, nb);
        // Alternate the two weight panels per row to stagger concurrent reads.
        if constexpr (kPairColumns)
            nb ^= (mb ^ (mb >> 4)) & 1;
        // Shift the first panel on alternate rows to stagger concurrent weight reads.
        if constexpr ((kInputWidth == kOutputWidth && kInputWidth == 5120) ||
                      (kLinearExpansion && kOutputWidth >= 16384)) {
            const uint32_t offset = kLinearExpansion ? num_n_blocks - 1 : 1;
            nb = (nb + (mb % 2) * offset) % num_n_blocks;
        }
    }
};

using Bf16BackwardTag = cutlass::platform::integral_constant<GemmType, GemmType::Normal>;
constexpr int kBackwardMmaRows = kLinearExpansion ? 2 : 4;
constexpr bool kNarrowContract = kBalanceWgrad && kInputWidth > kOutputWidth && kWgradGroup == 1 &&
                                  kShortDX == 192 && kShortDN == 384;
constexpr bool kPanelTail = kDgradTailRows && kDgradTailRows < 256 && kShortDN;
constexpr int kWgradSwizzle = kNarrowContract ? 1 : kPanelTail ? 2 :
                              (kInputWidth > kOutputWidth ? 32 : kWgradGroup);
constexpr bool kShortQuarter = kLinearExpansion && kScaledLead && kOutputWidth >= 16384;
constexpr bool kShortPanel = kPanelTail && kInputWidth == 7168;
constexpr int kDgradStrips = kShortQuarter ? 2 : (kShortPanel || kLinearExpansion || kPairColumns) ? 4 :
                            (kInputWidth <= kOutputWidth || kPairLoads ? 2 : 1);
// Group all four transposed strips on the unsplit output projection.
constexpr bool kWideWgrad = kInputWidth == 7168 && kOutputWidth == 5376 && !kSplitWave && !kSplitRow;
constexpr int kWgradStrips = kWideWgrad && !kNarrowContract ? 4 : (kInputWidth > kOutputWidth ? 2 : 1);
// A single 128- or 192-row dX tile also bounds the dW reduction.
constexpr bool kSingleTile = kOneRing && kShortDX == 64;
constexpr int kWgradStages = kSingleTile ? 2 : kOneRing && kShortDX >= 128 ? kShortDX / 64 : 4;
using WgradKernel = LinearTile<256,256,64,64,64,64,kWgradStages,true,true,true,true,
    Bf16BackwardTag, cutlass::bfloat16_t,1,false,false,false,true,true,kWgradSwizzle,
    kWideWgrad ? 4 : 2,kWgradStrips>;
// Stream the wide weight operand in dX for contracting projections.
constexpr int kDgradBCachePolicy = kWgradGroup > 1 && !kPairColumns ? 3 : 1;
using DgradKernel = LinearTile<256,256,64,64,64,64,4,true,true,true,true,
    Bf16BackwardTag, cutlass::bfloat16_t,kDgradBCachePolicy,false,false,false,false,true,1,kBackwardMmaRows,kDgradStrips>;

constexpr int kTailCols = kDgradTailRows && kShortDN ? kShortDN : 256;
constexpr int kWaveParts = kLinearExpansion && kScaledLead ? 4 : 2;

static __device__ __forceinline__ void dgrad_tail_tile(
        const DgradKernel::Params& x, char* smem, int row, int col) {
    constexpr bool panel = kDgradTailRows && kShortDN;
    constexpr int rows = kDgradTailRows ? kDgradTailRows : 256 / kWaveParts;
    constexpr int cols = kTailCols;
    constexpr int stages = kPanelTail && cols == 192 ? (rows == 128 ? 6 : 5) :
                           panel && (cols == 256 || rows + cols > 512) ? 3 : 4;
    constexpr int wm = rows == 160 ? 80 : rows / 4;
    constexpr int wn = rows == 160 ? 64 : cols / 4;
    using TailTile = LinearTile<rows,cols,64,wm,wn,64,stages,true,false,kInputWidth%cols==0,true,
        Bf16BackwardTag,cutlass::bfloat16_t,1,false,false,false,false,true,1,panel ? 1 : rows/64,panel ? 1 : 2>;
    using Loop = TailTile::Mainloop;
    const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
    Loop::Params p{x.ptr_A, x.ptr_B, x.M, x.N, x.K, x.lda, x.ldb};
    TailTile::Accumulator acc{};
    // All warps join the mainloop barriers, even when the tile uses just 14.
    constexpr int used = (rows / wm) * (cols / wn);
    const int r = warp < used ? warp / (cols / wn) : 0;
    const int c = warp % (cols / wn);
    Loop::run(p, smem, warp, r, c, 0, row, col, acc);
    if (warp >= used) return;
    if constexpr (panel)
        TailTile::Epilogue::store_with_c<false>(row, col, r, c, threadIdx.x % 32,
                                               x.ptr_D, x.N, x.M, x.N, acc);
    else TailTile::Epilogue::store_bf16_vector(row, col, r, c, threadIdx.x % 32,
                                          x.ptr_D, x.N, x.M, acc);
}

// Give extra dW panels to the CTAs that skip the last dX wave.
// After the prefix, all CTAs advance together in the original swizzle.
constexpr bool kBalanceBias = kBalanceWgrad && kShortDX &&
    ((kInputWidth == kOutputWidth) ||
     (kOneRing && (kOutputWidth == 5120 || kOutputWidth == 13824)));
constexpr int kBiasCTAs = (kOutputWidth + 1023) / 1024;

struct BalancedWgradScheduler : DenseGemmScheduler<256, 256, kWgradSwizzle> {
    int index, stride, remaining, prefix;
    __device__ BalancedWgradScheduler(Params const& p, int head, int lead, bool bias)
        : DenseGemmScheduler(p) {
        const int c = blockIdx.x;
        // Full bias groups need fewer loads on the critical path.
        stride = gridDim.x - head;
        constexpr int credit = kBalanceBias && !kOneRing ? 2 :
                               ((kSingleTile && kInputWidth <= kOutputWidth) || kOutputWidth == 13824 ? 3 : 8);
        const int skipped = kBalanceBias && bias && stride > kBiasCTAs ? min(lead - 1, credit) : 0;
        const int width = stride - kBiasCTAs;
        prefix = c < gridDim.x - kBiasCTAs ? skipped : 0;
        if (c < head) {
            remaining = 0;
            index = lead * stride - skipped * kBiasCTAs + c;
        } else {
            remaining = lead - skipped + prefix;
            index = (skipped - prefix) * width + c - head;
        }
    }
    __device__ __forceinline__ bool fetch_next_work(uint32_t& mb, uint32_t& nb) {
        if (index >= num_blocks) return false;
        get_swizzled_block_idx(num_aligned_m_blocks, index, mb, nb);
        const int step = prefix-- > 0 ? stride - kBiasCTAs : stride;
        index += --remaining > 0 ? step : gridDim.x;
        return true;
    }
};

// Each CTA gets a contiguous remainder after the full waves.
template <class Base, bool Input>
struct PanelScheduler : Base {
    int wave, limit, index, end;
    __device__ PanelScheduler(Base base, int credit, int count)
        : Base(base), wave(blockIdx.x) {
        constexpr int heavy = kInputWidth / (kShortDN ? kShortDN : 256) % 39;
        constexpr int step = kInputWidth <= 39 * 256 ? 2 : 4;
        auto prefix = [=](int c) {
            if constexpr (Input) return min(c, count) * step;
            return max(0, c - count) * credit + max(0, c - heavy) * kTailBonus;
        };
        limit = this->num_blocks - prefix(39);
        index = limit + prefix(wave);
        end = limit + prefix(wave + 1);
    }
    __device__ __forceinline__ bool fetch_next_work(uint32_t& mb, uint32_t& nb) {
        int i;
        if (wave < limit) {
            i = wave;
            wave += 39;
        } else {
            if (index == end) return false;
            i = index++;
        }
        if constexpr (Input) this->decode(i, mb, nb);
        else this->get_swizzled_block_idx(this->num_aligned_m_blocks, i, mb, nb);
        return true;
    }
};

extern "C" __global__ __launch_bounds__(512, 1)
void bf16_deep_gemm_cute_free_linear_backward(WgradKernel::Params w, DgradKernel::Params x,
                                              uint32_t uniform_waves, uint32_t busy_ctas, cutlass::bfloat16_t* db) {
    extern __shared__ char smem[];
    if constexpr (kInputWidth > 0 && kOutputWidth > 0) {
        w.M = w.scheduler.shape_m = x.K = x.lda = x.ldb = kOutputWidth;
        w.N = w.ldd = w.scheduler.shape_n = x.N = x.ldd = x.scheduler.shape_n = kInputWidth;
    }
    // Carry the dW pipeline across output tiles, including partial K rings.
    constexpr bool wan_up = kLinearExpansion && kInputWidth == 5120 && kOutputWidth == 13824 &&
                            !kSplitWave && !kShortDX && !kOneRing;
    constexpr bool paired = wan_up || kPairLoads || kOutputWidth >= 16384 ||
                            (!kLinearExpansion && kInputWidth <= kOutputWidth);
    constexpr auto order = paired ? mainloop::CopyOrder::PairedStrips : mainloop::CopyOrder::Default;
    using Scheduler = DenseGemmScheduler<256, 256, kWgradSwizzle>;
    using WgradPipeline = LinearPipeline<WgradKernel, false, true, true, true, true, 0, order, kWgradStages, kLastSteps>;
    if constexpr (kTailBonus) {
        PanelScheduler<Scheduler, false> sched(Scheduler(w.scheduler), uniform_waves, busy_ctas);
        WgradPipeline::run<true, false, false, false>(w, nullptr, smem, sched);
    } else if constexpr (kBalanceWgrad) {
        BalancedWgradScheduler sched(w.scheduler, busy_ctas, uniform_waves, db != nullptr);
        WgradPipeline::run<true, false, kOneRing, kSingleTile>(w, nullptr, smem, sched);
        busy_ctas = uniform_waves = 0;
    } else {
        WgradPipeline::run<true, false, kOneRing, kSingleTile>(w, nullptr, smem, Scheduler(w.scheduler));
    }

    if constexpr (kShortDX) {
        constexpr int bm = kShortDX ? kShortDX : 128;
        constexpr int bn = kShortDN ? kShortDN : 256;
        constexpr int wn = bn == 192 ? 48 : bn == 384 ? 96 : bn == 448 ? 112 : bn == 320 ? 80 :
                           bm == 160 && bn == 256 ? 32 : 64;
        constexpr int wm = bm / (16 / (bn / wn));
        constexpr int panels = (kInputWidth + bn - 1) / bn;
        static_assert(wm % 16 == 0 && (bm / wm) * (bn / wn) == 16);
        using Tile = LinearTile<bm, bn, 64, wm, wn, 64, (bm + bn > 512) ? 3 : 4,
            true, false, kInputWidth % bn == 0, true, Bf16BackwardTag, cutlass::bfloat16_t,
            1, false, false, false, false, true, 1, 1, 1>;
        using Loop = Tile::Mainloop;
        const int first = (blockIdx.x + gridDim.x - busy_ctas) % gridDim.x;
        const int height = (x.M + bm - 1) / bm;
        const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
        const int r = warp / (bn / wn), c = warp % (bn / wn);
        Loop::Params q{x.ptr_A, x.ptr_B, x.M, x.N, x.K, x.lda, x.ldb};
        for (int id = first; id < height * panels; id += gridDim.x) {
            if constexpr (kSingleTile && kInputWidth <= kOutputWidth) {
                linear_split_k<false, 256, 64>(x, smem, id);
                continue;
            }
            const int row = id % height * bm, col = id / height * bn;
            Tile::Accumulator acc = {};
            Loop::run(q, smem, warp, r, c, 0, row, col, acc);
            Tile::Epilogue::store_with_c<false>(row, col, r, c, threadIdx.x % 32,
                                                x.ptr_D, x.N, x.M, x.N, acc);
        }
        // Place the reduction on the CTAs with fewer dX tiles. Preserve ATen's four FP32 sums.
        if (!db || (kOutputWidth != 5120 && kOutputWidth != 13824)) return;
        const int tail = (height * panels) % gridDim.x;
        const int start = kBalanceBias ? (first + kBiasCTAs) % gridDim.x
                                       : (first + gridDim.x - tail) % gridDim.x;
        const int available = !kOneRing && kOutputWidth == 13824 ? gridDim.x - tail : gridDim.x;
        if (start >= available) return;
        for (int panel = start; panel * 1024 + warp * 64 < kOutputWidth; panel += available) {
            using T = cutlass::bfloat16_t;
            if constexpr (kSingleTile) {
                // Below 64 rows ATen uses four serial accumulators per column.
                if (x.M < 64) {
                    struct alignas(4) Pair { T x[2]; };
                    const int col = panel * 1024 + int(threadIdx.x) * 2;
                    float a[4][2] = {};
                    #pragma unroll 1
                    for (int i = 0; i < x.M; i += 4) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (i + j >= x.M) break;
                            auto v = *reinterpret_cast<const Pair*>(x.ptr_A + (i + j) * kOutputWidth + col);
                            a[j][0] += float(v.x[0]);
                            a[j][1] += float(v.x[1]);
                        }
                    }
                    Pair pair;
                    #pragma unroll
                    for (int l = 0; l < 2; ++l)
                        pair.x[l] = T(((a[0][l] + a[1][l]) + a[2][l]) + a[3][l]);
                    *reinterpret_cast<Pair*>(db + col) = pair;
                    continue;
                }
            }
            struct alignas(16) Pack { T x[8]; };
            const int lane = threadIdx.x % 32, part = lane / 8;
            const int col = panel * 1024 + (warp * 8 + lane % 8) * 8;
            float a[4][8] = {};
            auto accumulate = [&](int i, bool full) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int token = i + j * 4 + part;
                    if (full || token < x.M) {
                        auto v = *reinterpret_cast<const Pack*>(x.ptr_A + token * kOutputWidth + col);
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) a[j][l] += float(v.x[l]);
                    }
                }
            };
            if constexpr (kBalanceBias && !kOneRing) {
                // Only the last group can need per-lane bounds checks.
                #pragma unroll 2
                for (int i = 0; i + 15 < x.M; i += 16)
                    accumulate(i, true);
                if (x.M % 16) accumulate(x.M / 16 * 16, false);
            } else {
                #pragma unroll 1
                for (int i = 0; i < x.M; i += 16)
                    accumulate(i, false);
            }
            Pack pack;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                float s = ((a[0][l] + a[1][l]) + a[2][l]) + a[3][l];
                s += __shfl_xor_sync(0xffffffffu, s, 16);
                s += __shfl_xor_sync(0xffffffffu, s, 8);
                pack.x[l] = T(s);
            }
            if (!part) *reinterpret_cast<Pack*>(db + col) = pack;
        }
        return;
    }
    constexpr bool interleave = kPairColumns || (!kLinearExpansion && kWgradGroup == 1);
    constexpr auto dgrad_order = kPairColumns ? mainloop::CopyOrder::PairedFragments :
                                 (kPairLoads || kShortPanel) ? mainloop::CopyOrder::AlternatingFragments :
                                              mainloop::CopyOrder::Default;
    constexpr int odd_stage_warp = kShortPanel || wan_up || (kWgradGroup > 1 && !kPairLoads) ? 4 : 0;
    constexpr bool unroll = !kSplitWave && kOutputWidth < 8192 && 4 * kInputWidth == 3 * kOutputWidth;
    using DgradPipeline = LinearPipeline<DgradKernel, false, true, true, true, interleave, odd_stage_warp, dgrad_order>;
    if constexpr (!kSplitWave && !kSplitRow && !kDgradTailRows) {
        DgradPipeline::run<false, unroll>(x, nullptr, smem, DgradScheduler(x.scheduler, uniform_waves, busy_ctas));
    } else {
        if constexpr (kSplitRow || kDgradTailRows)
            x.scheduler.shape_m = (x.M / 256 - int(kDgradTailRows == 320)) * 256;
        DgradScheduler sched(x.scheduler, uniform_waves, busy_ctas);
        const int lead = DgradScheduler::split_lead(x.M);
        const uint32_t extra = busy_ctas * lead;
        const uint32_t tail = kSplitWave ? (sched.num_blocks + extra) % gridDim.x : 0;
        const uint32_t light = gridDim.x - busy_ctas;
        sched.num_blocks -= tail;
        if constexpr (kSplitWave && !kLinearExpansion)
            sched.uniform_waves = (sched.num_blocks + busy_ctas) / gridDim.x - 1;
        if constexpr (kTailBonus) {
            PanelScheduler<DgradScheduler, true> grouped(sched, uniform_waves, busy_ctas);
            DgradPipeline::run<false, unroll>(x, nullptr, smem, grouped);
        } else {
            DgradPipeline::run<false, unroll>(x, nullptr, smem, sched);
        }
        if constexpr (kDgradTailRows) {
            const uint32_t waves = (x.scheduler.shape_m + kOutputWidth - 1) / kOutputWidth;
            const uint32_t start = kTailBonus ? 0 : (sched.num_blocks + waves * busy_ctas) % gridDim.x;
            const int first = (blockIdx.x + gridDim.x - start) % gridDim.x;
            constexpr int width = kTailCols;
            for (int i = first; i < (kInputWidth + width - 1) / width; i += gridDim.x)
                dgrad_tail_tile(x, smem, x.scheduler.shape_m, i * width);
        } else if constexpr (kSplitWave) {
            // Assign the first pieces to the CTAs expected to finish earlier.
            const bool light_first = (kLinearExpansion && !kScaledLead) || x.M > lead * kOutputWidth;
            const int id = (blockIdx.x + (light_first ? light : 0)) % gridDim.x;
            if (id >= kWaveParts * tail) return;
            uint32_t mb, nb;
            sched.decode(sched.num_blocks + id / kWaveParts, mb, nb);
            const int row = mb * 256 + (256 / kWaveParts) * (id % kWaveParts), col = nb * 256;
            if (row >= x.M) return;
            dgrad_tail_tile(x, smem, row, col);
        } else {
            const int start = (sched.num_blocks + busy_ctas) % gridDim.x;
            const int first = int(blockIdx.x) - start;
            if (first < 0) return;
            for (int i = first; i < kInputWidth / 256; i += gridDim.x - start)
                dgrad_tail_tile(x, smem, x.scheduler.shape_m, i * 256);
        }
    }
}

}  // namespace deep_gemm
