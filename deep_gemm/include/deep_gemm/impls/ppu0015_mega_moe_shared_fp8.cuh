#pragma once
#include <deep_gemm/common/shared_fp8_params.cuh>
#include <deep_gemm/impls/ppu0015_fp8_channelwise_mega_moe_gemm1_mma.cuh>
#include <deep_gemm/epilogue/fp8_row_quant.cuh>

namespace deep_gemm {
template<int BM, int BN, int WM, int WN, int BK = 64>
struct MegaMoESharedFP8NativeConfig : mega_moe::fp8_channelwise::Gemm1MmaConfig<BM, BN, BK, WM, WN, 4> {
    using Base = mega_moe::fp8_channelwise::Gemm1MmaConfig<BM, BN, BK, WM, WN, 4>;
    using ArchTag = typename Base::ArchTag;
    using OperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, typename Base::ElementA,
        false, cute::Int<BM>, cute::Int<BK>, false, (BM + BN) * BK>;
    using OperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, typename Base::ElementB,
        false, cute::Int<BN>, cute::Int<BK>, true, (BM + BN) * BK>;
    using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<ArchTag,
        cutlass::gemm::MainloopPPUAiuA8W8OverlapPrologue<4, ::KernelAiuMultistageOverlapPrologue>,
        typename Base::TileShapeMNK, typename Base::ElementA, typename Base::StrideA,
        typename Base::ElementB, typename Base::StrideB, typename Base::TiledMma,
        typename OperandA::GmemTiledCopy, typename OperandA::SmemLayoutAtom, typename OperandA::SmemCopyAtom, cute::identity,
        typename OperandB::GmemTiledCopy, typename OperandB::SmemLayoutAtom, typename OperandB::SmemCopyAtom, cute::identity>;
};
template<int N, int K, int BM, int BN, int BlockK, int WM, int WN, bool Linear1,
         GatedActivation Activation, bool FastMath, bool EarlyQuant>
struct MegaMoESharedFP8 {
    using Params = SharedFP8Params;
    using Cfg = MegaMoESharedFP8NativeConfig<BM, BN, WM, WN, BlockK>;
    using Mainloop = typename Cfg::CollectiveMainloop;
    using Tile = typename Cfg::TileShapeMNK;
    static constexpr int MaxThreadsPerBlock = Cfg::ThreadNum;
    static constexpr int SharedStorageSize = sizeof(typename Mainloop::SharedStorage);

    template<class Accum>
    __device__ static void store(const Params& p, int rows, int mb, int nb, Accum& accum) {
        using namespace cute;
        const int m = mb * BM, n = nb * BN;
        const int valid_m = min(BM, rows - m), valid_n = min(BN, N - n);
        typename Cfg::TiledMma mma;
        auto coords = mma.get_thread_slice(threadIdx.x).partition_C(
            make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
        if constexpr (Linear1) {
            using ClampedSwiGLU = GatedActivationOp<GatedActivation::SwiGLU, true, true, FastMath>;
            using SwiGLU = GatedActivationOp<GatedActivation::SwiGLU, false, true, FastMath>;
            const bool clamp = p.clamp >= 0;
            const float limit = __bfloat162float(__float2bfloat16(p.clamp));
            CUTLASS_PRAGMA_UNROLL
            for (int warp_m = 0; warp_m < size<1>(coords); ++warp_m) {
                CUTLASS_PRAGMA_UNROLL
                for (int mma_m = 0; mma_m < size<1>(shape<0>(coords)); ++mma_m) {
                    const int base_m = get<0>(coords(make_coord(Int<0>{}, mma_m, Int<0>{}), warp_m, Int<0>{}));
                    if (base_m >= valid_m) continue;
                    CUTLASS_PRAGMA_UNROLL
                    for (int warp_n = 0; warp_n < size<2>(coords); ++warp_n) {
                        CUTLASS_PRAGMA_UNROLL
                        for (int mma_n = 0; mma_n < size<2>(shape<0>(coords)); mma_n += 2) {
                            auto gate_chunk = accum(make_coord(_, mma_m, mma_n), warp_m, warp_n);
                            auto up_chunk = accum(make_coord(_, mma_m, mma_n + 1), warp_m, warp_n);
                            const auto* gate = reinterpret_cast<const float*>(gate_chunk.data());
                            const auto* up = reinterpret_cast<const float*>(up_chunk.data());
                            constexpr int vec = int(size(gate_chunk));
                            const int tile_n = get<1>(coords(make_coord(Int<0>{}, mma_m, mma_n), warp_m, warp_n));
                            const int compact_n = (tile_n / 16) * 8 + tile_n % 8;
                            if (tile_n >= valid_n) continue;
                            float gates[vec], sigmoid[vec];
                            if constexpr (Activation == GatedActivation::SwiGLU) {
                                // Give the SFU independent work before consuming any sigmoid result.
                                CUTLASS_PRAGMA_UNROLL
                                for (int j = 0; j < vec; ++j) {
                                    gates[j] = clamp ? ClampedSwiGLU::prepare_gate(gate[j], limit) : gate[j];
                                    sigmoid[j] = SwiGLU::sigmoid(gates[j], limit);
                                }
                            }
                            CUTLASS_PRAGMA_UNROLL
                            for (int i = 0; i < vec / 2; ++i) {
                                const int row = base_m + i * 8;
                                if (row >= valid_m) continue;
                                auto* out = reinterpret_cast<__ppu_bfloat16*>(p.output) +
                                    uint64_t(m + row) * (N / 2) + n / 2 + compact_n;
                                if constexpr (Activation == GatedActivation::SwiGLU) {
                                    float pair[2];
                                    CUTLASS_PRAGMA_UNROLL
                                    for (int v = 0; v < 2; ++v) {
                                        const int j = 2 * i + v;
                                        const float silu = SwiGLU::gate_times_sigmoid(gates[j], sigmoid[j], limit);
                                        const float value = clamp ? ClampedSwiGLU::multiply_up(silu, up[j], limit)
                                                                  : SwiGLU::multiply_up(silu, up[j], limit);
                                        pair[v] = value;
                                    }
                                    *reinterpret_cast<uint32_t*>(out) = epilogue::quant::bf16_pair(pair[0], pair[1]);
                                } else {
                                    out[0] = epilogue::quant::bf16(routed_gated_activation<Activation, FastMath>(
                                        gate[2 * i], up[2 * i], p.clamp, p.alpha, p.beta, p.linear_beta));
                                    out[1] = epilogue::quant::bf16(routed_gated_activation<Activation, FastMath>(
                                        gate[2 * i + 1], up[2 * i + 1], p.clamp, p.alpha, p.beta, p.linear_beta));
                                }
                            }
                        }
                    }
                }
            }
        } else {
            using AtomLayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2, _2>>,
                                      Stride<Stride<_32, _1>, Stride<_16, _8, _128>>>;
            static_assert(is_same_v<typename Cfg::TiledMma::AtomLayoutC_TV, AtomLayout>);
            static_assert(N % 2 == 0 && BN % 2 == 0);
            static_assert([]() constexpr {
                constexpr auto probe = typename Cfg::TiledMma{}.get_thread_slice(_0{}).partition_C(
                    make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
                for (int i = 0; i < size(probe); i += 2) {
                    if (get<0>(probe(i)) != get<0>(probe(i + 1)) ||
                        get<1>(probe(i + 1)) != get<1>(probe(i)) + 1 ||
                        get<1>(probe(i)) % 2 != 0) return false;
                }
                return true;
            }(), "shared FP8 output requires adjacent aligned column pairs");
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(accum); i += 2) {
                const int row = get<0>(coords(i)), col = get<1>(coords(i));
                if (row < valid_m && col < valid_n)
                    reinterpret_cast<__ppu_bfloat162*>(p.output)[(uint64_t(m + row) * N + n + col) / 2] =
                        __floats2bfloat162_rn(accum(i), accum(i + 1));
            }
        }
        __syncthreads();
    }

    // Short W1 can use the metadata wait. Keep long projections behind SFA.
    static constexpr bool kOverlapDispatch = Linear1 && EarlyQuant && !DG_MEGAMOE_SPLIT_SYNC;
    static constexpr uint32_t cols = (N + BN - 1) / BN;
    static constexpr uint32_t warps = MaxThreadsPerBlock / 32;

    template<int CopyBlocks>
    __device__ static uint32_t producers(uint32_t rows) {
        return min(gridDim.x - CopyBlocks, ((rows + BM - 1) / BM) * cols);
    }

    template<int CopyBlocks>
    __device__ static uint32_t quantizers(uint32_t rows) {
        return min(producers<CopyBlocks>(rows), (rows + warps - 1) / warps);
    }

    __device__ static void wait_for(const uint32_t* counter, uint32_t count) {
        if (threadIdx.x == 0)
            while (tix::ld_acq(counter) != count) {}
        __syncthreads();
    }

    template<int CopyBlocks = 0>
    __device__ static void run(const Params& p, uint32_t rows, char* smem, uint32_t quant_blocks = 0) {
        using namespace cute;
        if (blockIdx.x < CopyBlocks) return;
        const uint32_t mtiles = (rows + BM - 1) / BM;
        const uint32_t total = mtiles * cols;
        // Early W1 and its quantizers start opposite the low-ID SFA workers.
        // W2 already uses descending CTA order.
        const uint32_t worker = Linear1 && !kOverlapDispatch
            ? blockIdx.x - CopyBlocks : gridDim.x - 1 - blockIdx.x;
        const auto ticket_for = [&](uint32_t ordinal) {
            return worker + ordinal * (gridDim.x - CopyBlocks);
        };
        if (ticket_for(0) >= total) return;
#if DG_MEGAMOE_FP4_DECODE
        if constexpr (!Linear1)
            wait_for(&p.control->quant_ready, quant_blocks);
#endif
        const auto tile_for = [&](uint32_t ticket) {
            const uint32_t first_m = (ticket / (8 * cols)) * 8;
            const uint32_t offset = ticket % (8 * cols);
            const uint32_t span_m = min(8u, mtiles - first_m);
            return make_coord(first_m + offset % span_m, offset / span_m);
        };
        const auto args_for = [&](int mb, int nb) {
            const int m = mb * BM, n = nb * BN;
            const int vm = min(BM, int(rows) - m), vn = min(BN, N - n);
            typename Cfg::StrideA da = cutlass::make_cute_packed_stride(typename Cfg::StrideA{}, make_shape(vm, K, 1));
            typename Cfg::StrideB db = cutlass::make_cute_packed_stride(typename Cfg::StrideB{}, make_shape(vn, K, 1));
            return typename Mainloop::Arguments{
                reinterpret_cast<const typename Cfg::ElementA*>(p.a) + uint64_t(m) * K, da,
                reinterpret_cast<const typename Cfg::ElementB*>(p.b) + uint64_t(n) * K, db,
                p.scale_a + m, p.scale_b + n};
        };
        auto tile = tile_for(ticket_for(0));
        auto args = args_for(get<0>(tile), get<1>(tile));
        auto shape = make_shape(min(BM, int(rows) - int(get<0>(tile)) * BM), min(BN, N - int(get<1>(tile)) * BN), K, Int<1>{});
        Mainloop first(args, shape);
        auto inputs = first.load_init(shape, make_coord(0, 0, _, 0), args, 0, 0, args.ptr_A, args.ptr_B);
        int count = size<2>(get<0>(inputs)), iter = 0, pipe = 0;
        first.prologue(inputs, iter, count, threadIdx.x, pipe, true, smem);
        for (uint32_t ordinal = 0; ticket_for(ordinal) < total; ++ordinal) {
            Mainloop mainloop(args, shape);
            typename Cfg::TiledMma mma;
            auto accum = partition_fragment_C(mma, take<0, 2>(Tile{}));
            clear(accum);
            const int scale_pipe = (pipe + size<2>(get<0>(inputs))) % 4;
            const int compute_pipe = pipe == 0 ? 3 : pipe - 1;
            auto residue = make_tuple(get<0>(shape), get<1>(shape), K - size<1>(get<0>(inputs)) * size<2>(get<0>(inputs)));
            mainloop(accum, inputs, accum, iter, count, residue, threadIdx.x, compute_pipe, scale_pipe, smem);
            const bool has_next = ticket_for(ordinal + 1) < total;
            const auto next_tile = has_next ? tile_for(ticket_for(ordinal + 1)) : tile;
            auto next_args = args_for(get<0>(next_tile), get<1>(next_tile));
            auto next_shape = make_shape(min(BM, int(rows) - int(get<0>(next_tile)) * BM), min(BN, N - int(get<1>(next_tile)) * BN), K, Int<1>{});
            Mainloop next(next_args, next_shape);
            inputs = next.load_init(next_shape, make_coord(0, 0, _, 0), next_args, 0, 0, next_args.ptr_A, next_args.ptr_B);
            count = size<2>(get<0>(inputs));
            iter = 0;
            pipe = (scale_pipe + 1) % 4;
            next.prologue(inputs, iter, count, threadIdx.x, pipe, has_next, smem);
            mainloop.dequant(accum, accum, threadIdx.x, scale_pipe, smem);
            store(p, rows, get<0>(tile), get<1>(tile), accum);
            tile = next_tile;
            args = next_args;
            shape = next_shape;
        }
        // Routed work reuses this storage after the shared pipeline retires.
        cp_async_wait<0>();
        __syncthreads();
        if constexpr (Linear1 && EarlyQuant) {
            // Only active W1 writers publish. Other CTAs keep processing routed work.
            comm::fence_route_writes();
            if (threadIdx.x == 0) tix::atomic_add_rel(&p.control->up_ready, 1);
            const uint32_t workers = quantizers<CopyBlocks>(rows);
            if (worker < workers) {
                wait_for(&p.control->up_ready, producers<CopyBlocks>(rows));
                quantize(p, rows, worker, workers);
#if DG_MEGAMOE_FP4_DECODE
                // Only the single-kernel path can consume FP8 before L1 exits.
                comm::fence_route_writes();
                if (threadIdx.x == 0) tix::atomic_add_rel(&p.control->quant_ready, 1);
#endif
            }
        }
    }

    __device__ static void finish_linear1(const Params& p, uint32_t rows, layout::MegaMoESignals* signals) {
        if constexpr (EarlyQuant) return;
        // Join all N tiles before computing a whole-row scale. All CTA writers
        // release data before the local grid barrier, including copy CTAs.
        __syncwarp();
        if ((threadIdx.x & 31) == 0) __ppu_threadfence_system_uncache();
        comm::grid_sync(*signals, gridDim.x, blockIdx.x, threadIdx.x);
        quantize(p, rows, blockIdx.x, gridDim.x);
    }

    __device__ static void quantize(const Params& p, uint32_t rows, uint32_t worker, uint32_t workers) {
        // Each warp owns a complete row.
        const uint32_t warp = cutlass::canonical_warp_idx_sync();
        for (uint32_t first = worker * warps; first < rows; first += workers * warps) {
            const uint32_t row = first + warp;
            if (row < rows) {
                constexpr int Width = N / 2;
                const uint64_t offset = uint64_t(row) * Width;
                const auto* input = reinterpret_cast<const __ppu_bfloat16*>(p.output) + offset;
                auto* output = p.quantized + offset;
                if constexpr (Width % 256 == 0 && Width <= 3072)
                    quantize_fp8_row_buffered<Width>(input, output, p.output_scale + row);
                else
                    quantize_fp8_row<32>(input, output, p.output_scale + row, Width, nullptr);
            }
        }
    }
};
}  // namespace deep_gemm
