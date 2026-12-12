#pragma once
#include <deep_gemm/common/shared_fp8_params.cuh>
#include <deep_gemm/impls/fp8_channelwise_mega_moe_gemm1_mma.cuh>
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
template<int N, int K, int BM, int BN, int WM, int WN, bool Linear1,
         GatedActivation Activation, bool FastMath>
struct MegaMoESharedFP8Native {
    using Params = SharedFP8Params;
    static constexpr bool WideShape = BM == 256 && BN == 256 && WM == 64 && WN == 64;
    static constexpr int BlockK = WideShape &&
        (Linear1 ? N == 4608 && K == 5120 : N == 5120 && K == 2304) ? 128 : 64;
    using Cfg = MegaMoESharedFP8NativeConfig<BM, BN, WM, WN, BlockK>;
    using Mainloop = typename Cfg::CollectiveMainloop;
    using Tile = typename Cfg::TileShapeMNK;
    static constexpr int MaxThreadsPerBlock = Cfg::ThreadNum;
    static constexpr int SharedStorageSize = sizeof(typename Mainloop::SharedStorage);
    static constexpr bool kFP8 = true;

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
#if DG_MEGAMOE_PREFILL_L1_SHARED_SWIGLU
            // The FP4 host entry has already checked the SwiGLU limit.
            // Keep its BF16 rounding, but avoid branching for every output pair.
            static_assert(WideShape && N == 4608 && K == 5120 && Activation == GatedActivation::SwiGLU);
            constexpr bool paired = true;
#else
            constexpr bool paired = false;
#endif
            const bool clamp = paired || p.clamp >= 0;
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
                            if (!paired && tile_n >= valid_n) continue;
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
                                        if constexpr (paired) pair[v] = value;
                                        else out[v] = epilogue::quant::bf16(value);
                                    }
                                    if constexpr (paired) {
                                        // Each lane owns two adjacent BF16 values at an even
                                        // column. Preserve the row layout for per-token quantization.
                                        *reinterpret_cast<uint32_t*>(out) = epilogue::quant::bf16_pair(pair[0], pair[1]);
                                    }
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
#if DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS == 2
            static_assert(WideShape && N == 5120 && K == 2304);
            // Dense rows stay local. Match the routed bulk load's register
            // order so the common reduce path needs no cross-lane shuffle.
            const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
            CUTLASS_PRAGMA_UNROLL
            for (int im = 0; im < 4; ++im) {
                CUTLASS_PRAGMA_UNROLL
                for (int mm = 0; mm < 2; ++mm) {
                    const int row = 64 * im + 16 * (warp % 4) + lane / 4 + 8 * mm;
                    if (row >= valid_m) continue;
                    CUTLASS_PRAGMA_UNROLL
                    for (int mn = 0; mn < 2; ++mn) {
                        const int slot = 8 * (warp / 4) + 4 * mn + lane % 4;
                        reinterpret_cast<int4*>(p.output)[(uint64_t(m + row) * N + n) / 8 + slot] =
                            epilogue::pack_prefill_pairs(accum, im, mm, mn);
                    }
                }
            }
#else
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(accum); i += 2) {
                const int row = get<0>(coords(i)), col = get<1>(coords(i));
                if (row < valid_m && col < valid_n)
                    reinterpret_cast<__ppu_bfloat162*>(p.output)[(uint64_t(m + row) * N + n + col) / 2] =
                        __floats2bfloat162_rn(accum(i), accum(i + 1));
            }
#endif
        }
        __syncthreads();
    }

    template<int CopyBlocks = 0>
    __device__ static void run(const Params& p, uint32_t rows, char* smem) {
        using namespace cute;
        if (blockIdx.x < CopyBlocks) return;
        constexpr uint32_t cols = (N + BN - 1) / BN;
        const uint32_t mtiles = (rows + BM - 1) / BM;
        const uint32_t total = mtiles * cols;
        const auto ticket_for = [&](uint32_t ordinal) {
            if constexpr (Linear1)
                return (blockIdx.x - CopyBlocks) * 2 + (ordinal / 2) * 2 * (gridDim.x - CopyBlocks) + ordinal % 2;
            else
                return gridDim.x - 1 - blockIdx.x + ordinal * gridDim.x;
        };
        if (ticket_for(0) >= total) return;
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
    }

};
}
