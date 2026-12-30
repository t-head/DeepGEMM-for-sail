#pragma once
#include <accutlass.hpp>
#include <cutlass/gemm/config/gemm_operands.hpp>
#include <cutlass/gemm/config/gemm_configs.hpp>
#include <deep_gemm/mma/ppu0015_fp4_mma.cuh>
#include <deep_gemm/epilogue/ppu0015_fp4_epilogue_silu_and_mul_post_quant.cuh>
#include <deep_gemm/impls/ep8_decode/combine.cuh>
#include <tools/util/include/cutlass/util/packed_stride.hpp>

namespace deep_gemm::ep8_decode {
using namespace cute;

// One lane per local expert. A warp prefix sum gives the first M tile for
// each expert. Interleave adjacent M tiles so B can be reused across rows.
template <int BM> struct Scheduler {
    uint32_t live, first, tiles, total, task = blockIdx.x;
    __device__ explicit Scheduler(const int *counts) {
        const unsigned lane = threadIdx.x % 32;
        live = __ldg(counts + lane);
        tiles = (live + BM - 1) / BM;
        unsigned end = tiles;
#pragma unroll
        for (unsigned d = 1; d < 32; d *= 2) {
            unsigned prev = __shfl_up_sync(0xffffffffu, end, d);
            if (lane >= d)
                end += prev;
        }
        first = end - tiles;
        total = __shfl_sync(0xffffffffu, end, 31);
    }
    __device__ bool next(unsigned nb, unsigned &e, unsigned &m, unsigned &i, unsigned &j) {
        const unsigned mi = task / nb;
        if (mi >= total)
            return false;
        e = __ffs(__ballot_sync(0xffffffffu, mi >= first && mi < first + tiles)) - 1;
        m = __shfl_sync(0xffffffffu, live, e);
        const unsigned local = task - __shfl_sync(0xffffffffu, first, e) * nb;
        const unsigned start = (local / (2 * nb)) * 2;
        const unsigned width = min(2u, (m + BM - 1) / BM - start);
        i = start + (local % (2 * nb)) % width;
        j = (local % (2 * nb)) / width;
        task += gridDim.x;
        return true;
    }
};

// Use the same quantization epilogue and AIU primitives as the public
// MXFP4 implementation. K is in packed bytes. Both shapes use two warps.
template <bool Up> struct Experts {
    static constexpr int N = Up ? 4096 : 6144, K = Up ? 3072 : 1024;
    static constexpr int BM = Up ? 16 : 32, BN = 64, BK = 128, Capacity = 1024;
    using Arch = cutlass::arch::PPU0015;
    using A =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<Arch, cutlass::float4_t, false, Int<BM>, Int<BK>, false>;
    using B =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<Arch, cutlass::float4_t, false, Int<BN>, Int<BK>, true>;
    template <int Rows>
    using Scale = cutlass::gemm::config::DefaultGemm_AIU_Operand<Arch, uint16_t, true, Int<Rows>, Int<BK / 32>,
                                                                 true, 0, false>;
    using SA = Scale<BM>;
    using SB = Scale<BN>;
    using Tile = Shape<Int<BM>, Int<BN>, Int<BK>>;
    using Mma =
        TiledMMA<MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>, Layout<Shape<Int<BM / 16>, Int<32 / BM>, _1>>>;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Main = cutlass::gemm::collective::CollectiveMmaScaleFp4<
        cutlass::gemm::MainloopWithScalePPU0015Aiu<Up ? 3 : 2>, Tile, cutlass::float4_t,
        cutlass::detail::TagToStrideA_t<Row>, cutlass::float4_t, cutlass::detail::TagToStrideB_t<Col>, Mma,
        typename A::GmemTiledCopy, typename A::SmemLayoutAtom, typename A::SmemCopyAtom, identity,
        typename B::GmemTiledCopy, typename B::SmemLayoutAtom, typename B::SmemCopyAtom, identity, uint16_t,
        cutlass::detail::TagToStrideA_t<Col>, typename SA::GmemTiledCopy, typename SA::SmemLayoutAtom, uint16_t,
        cutlass::detail::TagToStrideB_t<Row>, typename SB::GmemTiledCopy, typename SB::SmemLayoutAtom>;
    using Stride = cutlass::detail::TagToStrideC_t<Row>;
    using Op = cutlass::epilogue::thread::LinearCombination<uint8_t, 2, float, float,
                                                            cutlass::epilogue::thread::ScaleType::Nothing,
                                                            cutlass::FloatRoundStyle::round_to_nearest, float>;
    using Epilogue =
        cutlass::epilogue::collective::EpilogueSiluAndMulPostQuant<Stride, Stride, Op,
                                                                   cutlass::gemm::EpilogueDefault, true, false>;
    union Storage {
        typename Main::SharedStorage main;
        typename Epilogue::SharedStorage ep;
    };
    static_assert(!Up || Epilogue::get_shared_storage_size(BM, BN) <= sizeof(Storage));
    static_assert(size(Mma{}) == 64);
    __device__ static void run(const uint8_t *x, const uint16_t *xs, const int *counts, const uint8_t *w,
                               const uint16_t *ws, uint8_t *act, uint16_t *as, const int64_t *spec) {
        __shared__ __align__(128) char smem[sizeof(Storage)];
        __ppu_prefetch_KSD((void *)counts);
        ReturnContext ctx{};
        if constexpr (!Up)
            ctx = load_return_context(spec);
        Scheduler<BM> scheduler(counts);
        unsigned e, m, i, j;
#pragma clang loop licm(disable)
        while (scheduler.next(N / BN, e, m, i, j)) {
            auto shape = make_shape(int(m), N, K, 1);
            auto coord = make_coord(i, j, _, 0);
            typename Main::Params tile{
                {int(m), N, K},
                reinterpret_cast<const cutlass::float4_t *>(x + e * Capacity * K),
                cutlass::make_cute_packed_stride(typename Main::StrideA{}, make_shape(Capacity, K, 1)),
                reinterpret_cast<const cutlass::float4_t *>(w + e * N * K),
                cutlass::make_cute_packed_stride(typename Main::StrideB{}, make_shape(N, K, 1)),
                xs + e * Capacity * (K / 32),
                cutlass::make_cute_packed_stride(typename Main::StrideSFA{}, make_shape(Capacity, K / 32, 1)),
                ws + e * N * (K / 32),
                cutlass::make_cute_packed_stride(typename Main::StrideSFB{}, make_shape(N, K / 32, 1))};
            Mma mma;
            Tensor acc = partition_fragment_C(mma, take<0, 2>(Tile{}));
            auto residue = Main::compute_tile(tile, shape, coord, acc, threadIdx.x, smem);
            if constexpr (Up) {
                typename Epilogue::Params out{};
                out.ptr_D = act + e * Capacity * (N / 4);
                out.dD = cutlass::make_cute_packed_stride(Stride{}, make_shape(Capacity, N, 1));
                out.ptr_SFD = as + e * Capacity * (N / 128);
                out.shape_m = Capacity;
                Epilogue ep(out, reinterpret_cast<Storage *>(smem)->ep);
                ep(shape, Tile{}, coord, acc, mma, residue, threadIdx.x, smem);
            } else {
                push_return_tile_warp<BM, BN, N, 8>(acc, mma, ctx, e, i, j, min(unsigned(BM), m - i * BM));
            }
            __syncthreads();
        }
        if constexpr (!Up)
            __threadfence_system();
    }
};
} // namespace deep_gemm::ep8_decode
