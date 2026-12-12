#pragma once
#include <deep_gemm/common/shared_fp8_params.cuh>
#include <deep_gemm/impls/fp8_channelwise_mega_moe_gemm1_mma.cuh>
#include <deep_gemm/epilogue/fp8_row_quant.cuh>
#include <deep_gemm/impls/mega_moe_shared_fp8_native.cuh>

namespace deep_gemm {
// Reuse the native E4M3 A8W8 collective, including row/channel rescaling.
// Shared work is dense; it has no routing or remote stores.
template<int N, int K, int BM, int BN, int WM, int WN, bool Linear1,
         GatedActivation Activation, bool FastMath, bool Compact = false, bool NativeDecode = false>
struct MegaMoESharedFP8 {
    using Params = SharedFP8Params;
    using Cfg = mega_moe::fp8_channelwise::Gemm1MmaConfig<BM, BN, Compact && Linear1 ? 64 : 128, WM, WN, 2>;
    using Mainloop = typename Cfg::CollectiveMainloop;
    using Tile = typename Cfg::TileShapeMNK;
    static constexpr int MaxThreadsPerBlock = Cfg::ThreadNum;
    static constexpr bool UseNative = !Linear1 || NativeDecode ||
        (N == 4608 && K == 5120 && BM == 256 && BN == 256 && WM == 64 && WN == 64);
    using NativeGemm = MegaMoESharedFP8Native<N, K, BM, Compact && !Linear1 ? BN / 2 : BN,
        WM, Compact && !Linear1 ? WN / 2 : WN, Linear1, Activation, FastMath>;
    static constexpr int SharedStorageSize = UseNative ? NativeGemm::SharedStorageSize :
        sizeof(typename Mainloop::SharedStorage);
    static constexpr bool kFP8 = true;

    __device__ static void compute(const Params& p, int rows, int mb, int nb, char* smem) {
        using namespace cute;
        const int m = mb * BM, n = nb * BN;
        const int valid_m = min(BM, rows - m), valid_n = min(BN, N - n);
        const auto* a = reinterpret_cast<const typename Cfg::ElementA*>(p.a) + uint64_t(m) * K;
        const auto* b = reinterpret_cast<const typename Cfg::ElementB*>(p.b) + uint64_t(n) * K;
        if constexpr (Linear1) {
            mega_moe::fp8_channelwise::gemm1_swiglu_mma_block<Cfg, Activation>(
                a, p.scale_a + m, b, p.scale_b + n,
                reinterpret_cast<__ppu_bfloat16*>(p.output) + uint64_t(m) * (N / 2) + n / 2,
                N / 2, valid_m, valid_m, valid_n, K, threadIdx.x, smem,
                p.clamp, p.alpha, p.beta, p.linear_beta);
        } else {
            typename Cfg::StrideA da = cutlass::make_cute_packed_stride(typename Cfg::StrideA{}, make_shape(valid_m, K, 1));
            typename Cfg::StrideB db = cutlass::make_cute_packed_stride(typename Cfg::StrideB{}, make_shape(valid_n, K, 1));
            typename Mainloop::Arguments args{a, da, b, db, p.scale_a + m, p.scale_b + n};
            const auto shape = make_shape(valid_m, valid_n, K, Int<1>{});
            Mainloop mainloop(args, shape);
            auto inputs = mainloop.load_init(shape, make_coord(0, 0, _, 0), args, valid_m, 0, 0, a, b);
            typename Cfg::TiledMma mma;
            auto accum = partition_fragment_C(mma, take<0, 2>(Tile{}));
            clear(accum);
            auto ga = get<0>(inputs);
            const auto residue = make_tuple(valid_m, valid_n, K - size<1>(ga) * size<2>(ga));
            mainloop(accum, inputs, accum, mega_moe::fp8_channelwise::KTileIter{0}, size<2>(ga),
                     residue, threadIdx.x, cutlass::canonical_warp_idx_sync(), smem);
            auto coords = mma.get_thread_slice(threadIdx.x).partition_C(make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
            // This MMA layout assigns adjacent columns to each register pair.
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
            // Keep indexing static to avoid spilling the accumulator fragment.
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(accum); i += 2) {
                const int row = get<0>(coords(i)), col = get<1>(coords(i));
                if (row < valid_m && col < valid_n)
                    reinterpret_cast<__ppu_bfloat162*>(p.output)[(uint64_t(m + row) * N + n + col) / 2] =
                        __floats2bfloat162_rn(accum(i), accum(i + 1));
            }
            __syncthreads();
        }
    }

    template<int CopyBlocks = 0>
    __device__ static void run(const Params& p, uint32_t rows, char* smem) {
        if constexpr (UseNative) {
            NativeGemm::template run<CopyBlocks>(p, rows, smem);
        } else {
            if (blockIdx.x < CopyBlocks) return;
            constexpr uint32_t cols = (N + BN - 1) / BN;
            const uint32_t mtiles = (rows + BM - 1) / BM;
            auto execute = [&](uint32_t ticket) {
                const uint32_t first_m = (ticket / (8 * cols)) * 8;
                const uint32_t offset = ticket % (8 * cols);
                const uint32_t span_m = min(8u, mtiles - first_m);
                compute(p, rows, first_m + offset % span_m, offset / span_m, smem);
            };
            // Preserve the existing two-ticket shared prefix and 8M x 1N order.
            const uint32_t base = (blockIdx.x - CopyBlocks) * 2;
            // Explicit calls avoid the dynamic inner loop's register pressure
            // while preserving the two-ticket order and the final partial pair.
            for (uint32_t first = base; first < mtiles * cols; first += 2 * (gridDim.x - CopyBlocks)) {
                execute(first);
                if (first + 1 < mtiles * cols) execute(first + 1);
            }
        }
    }

    __device__ static void finish_linear1(const Params& p, uint32_t rows, layout::MegaMoESignals* signals, char* smem) {
        // Join all N tiles before computing a whole-row scale. All CTA writers
        // release data before the local grid barrier, including copy CTAs.
        if ((threadIdx.x & 31) == 0) __ppu_threadfence_system_uncache();
        comm::grid_sync(*signals, gridDim.x, blockIdx.x, threadIdx.x);
        // Each warp owns a complete row; no inter-warp reduction is needed.
        constexpr uint32_t warps = MaxThreadsPerBlock / 32;
        const uint32_t warp = cutlass::canonical_warp_idx_sync();
        for (uint32_t first = blockIdx.x * warps; first < rows; first += gridDim.x * warps) {
            const uint32_t row = first + warp;
            if (row < rows) {
                constexpr int Width = N / 2;
                const uint64_t offset = uint64_t(row) * Width;
                const auto* input = reinterpret_cast<const __ppu_bfloat16*>(p.output) + offset;
                auto* output = p.quantized + offset;
                if constexpr (Width == 2304)
                    quantize_fp8_row_buffered<Width>(input, output, p.output_scale + row);
                else
                    quantize_fp8_row<32>(input, output, p.output_scale + row, Width, nullptr);
            }
        }
        // Stage2 is a subsequent kernel on the same stream.
    }
};
}
