#pragma once

#include <deep_gemm/impls/ppu0015_fp8_q_b_epilogue.cuh>
#include <deep_gemm/impls/ppu0015_fp8_q_b_pipeline.cuh>

namespace deep_gemm::q_b_detail {
using namespace cute;

// Complete full grid rounds first. A small remaining wave is split along M
// inside the same launch, while retaining the original K accumulation order.
template<class Scheduler, int Factor, class Output>
struct FullRoundsScheduler : Scheduler {
    using Params = typename Scheduler::Params;
    uint32_t full_limit;

    CUTLASS_DEVICE explicit FullRoundsScheduler(Params const& params) : Scheduler(params) {
        const uint32_t remaining = this->num_blocks % gridDim.x;
        full_limit = this->num_blocks -
            ((remaining && remaining * Factor <= gridDim.x) ? remaining : 0);
    }

    // Full blocks and split tails must use the same permutation.
    CUTLASS_DEVICE void map_work(uint32_t id, uint32_t& m, uint32_t& n) {
        const uint32_t rows = this->num_aligned_m_blocks;
        if constexpr (Output::kSplitIndex) {
            this->get_swizzled_block_idx(rows, id, m, n);
            return;
        }
        // Main Q spans exactly 128 N tiles. Pair adjacent M tiles for B
        // reuse, leaving an odd final row in linear order.
        constexpr uint32_t cols = 32768 / Scheduler::BLOCK_N;
        const uint32_t row = id / cols;
#if defined(DG_Q_B_PREFILL)
        // With an odd number of full Q8 tiles along M, only the last one
        // is unpaired. Select between two column indices, avoiding a variable shift.
        constexpr bool odd_q8 = DG_Q_B_PREFILL == 1 && Output::kNativeQ8 && Output::kFullRows;
        const bool paired = DG_Q_B_PREFILL == 2 ||
            (odd_q8 ? row + 1u != rows : (row | 1u) < rows);
#else
        constexpr bool odd_q8 = false;
        if constexpr (Output::kVectorRope && !Output::kSingleTile) {
            if (rows == 2) {
                // Pair M rows for B reuse. Start each RoPE group after
                // the workers assigned an extra full tile, on an even id.
                const uint32_t extra = (2 * cols) % gridDim.x;
                const uint32_t next_wave = ((cols + gridDim.x - 1) / gridDim.x) * gridDim.x;
                const uint32_t first = (extra + (row ? next_wave : 0u) + 1u) & ~1u;
                m = id & 1u;
                n = ((id - first - 16u) & (cols - 2)) | row;
                return;
            }
        }
        const bool paired = (row | 1u) < rows && (!Output::kFullRows || rows < 8);
#endif
        m = paired ? ((row & ~1u) | (id & 1u)) : row;
        n = odd_q8 ? (paired ? id / 2 : id) : (id >> int(paired)) % cols;
#if defined(DG_Q_B_PREFILL)
        // Q8 uses a fixed column permutation; BF16 rotates by one wave.
        n = (n + cols - (Output::kNativeQ8 ? 104u : gridDim.x)) % cols;
#else
        if constexpr (Output::kFullRows || Output::kVectorRope) {
            // Rotate a single M tile by exactly the number of unsplit
            // blocks. Its split columns then start at zero, as in prefetch.
            if (rows != 3) {
                const uint32_t shift = Output::kSingleTile ? cols - Output::kPrefetchCols :
                    gridDim.x + (rows == 4 && m >= 2 ? (this->num_blocks - full_limit) * Factor : 0u);
                n = (n + cols - shift) % cols;
            }
        }
#endif
    }

    CUTLASS_DEVICE bool fetch_next_work(uint32_t& m, uint32_t& n) {
        const uint32_t id = this->current_iter++ * gridDim.x + blockIdx.x;
        if (id >= full_limit) {
            m = this->num_aligned_m_blocks;
            n = this->num_n_blocks;
            return false;
        }
        map_work(id, m, n);
        return true;
    }
};

template<class ProblemShape, class Mainloop, class Output, class Scheduler,
         int TailFactor = (Output::kNativeQ8 ? 2 : 4), bool ShortTail = false>
class TailKernel : public cutlass::gemm::kernel::DenseGemmKernel<
    ProblemShape, Mainloop, Output,
    FullRoundsScheduler<Scheduler, TailFactor, Output>, true> {
    static constexpr int Factor = TailFactor;
    static_assert(Factor == 2 || Factor == 4, "Q_B tail splitting requires Factor 2 or 4");
    using Schedule = FullRoundsScheduler<Scheduler, Factor, Output>;
    using Base = cutlass::gemm::kernel::DenseGemmKernel<ProblemShape, Mainloop, Output, Schedule, true>;
    static constexpr int BM = Mainloop::CTA_M;
    static constexpr int BN = Mainloop::CTA_N;
    static constexpr int BK = Mainloop::CTA_K;
    static constexpr int TM = BM / Factor;
    using ElementA = typename Mainloop::ElementA;
    using ElementB = typename Mainloop::ElementB;
    using TiledMma = typename Mainloop::TiledMma;
    using TailShape = Shape<Int<TM>, Int<BN>, Int<BK>>;
    using TailA = cutlass::gemm::config::DefaultGemm_AIU_Operand<typename Mainloop::ArchTag,
        ElementA, false, Int<TM>, Int<BK>, false, TM * BK>;
    using TailMainloop = cutlass::gemm::collective::CollectiveMma<
        typename Mainloop::ArchTag, typename Mainloop::DispatchPolicy, TailShape,
        ElementA, typename Mainloop::StrideA, ElementB, typename Mainloop::StrideB,
        TiledMma, typename TailA::GmemTiledCopy, typename TailA::SmemLayoutAtom,
        typename TailA::SmemCopyAtom, cute::identity,
        typename Mainloop::GmemTiledCopyB, typename Mainloop::SmemLayoutAtomB,
        typename Mainloop::SmemCopyAtomB, cute::identity>;
    using TailOutput = Epilogue<Output::kNativeQ8, !Output::kProjected, TM, BN, Output::kSplitIndex,
                                false, Output::kVectorRope, Output::kPrefetchCols, Output::kProjected>;

public:
    using Params = typename Base::Params;

    CUTLASS_DEVICE void operator()(Params const& params, char* smem) {
        static_assert(BM == 256 && BN == 256 && BK == 128,
                      "Q_B tail splitting requires the measured canonical geometry");
        static_assert(sizeof(typename TailMainloop::SharedStorage) <= Base::SharedStorageSize);
        // Standalone Q-B validates contiguous [M,1280] and [32768,1280]
        // operands. Expose those constants to the mainloop and scheduler.
        auto main_params = params;
        if constexpr (ShortTail) {
            static_assert(Factor == 2 && Output::kVectorRope && Output::kFullRows);
            main_params.scheduler.shape_m = params.scheduler.shape_m / BM * BM;
        }
        if constexpr (Output::kSingleTile && Output::kFullRows)
            main_params.scheduler.shape_m = BM;
        if constexpr (!Output::kSplitIndex) {
            main_params.scheduler.shape_n = 32768;
            main_params.scheduler.shape_k = 1280;
            main_params.mainloop.dA = make_stride(int64_t(1280), Int<1>{}, int64_t(main_params.scheduler.shape_m) * 1280);
            main_params.mainloop.dB = make_stride(int64_t(1280), Int<1>{}, int64_t(32768) * 1280);
        }

        if constexpr (Output::kSingleTile) {
            static_assert(Factor == 2 && Mainloop::DispatchPolicy::Stages == 4);
            // Tail stages 0/1 occupy [32,64) and [96,160) KiB. The full
            // block still needs its scales at 64 and 192 KiB during prefetch.
            constexpr int offset = 2 * TM * BK;
            static_assert(offset + sizeof(typename TailMainloop::SharedStorage) <= Base::SharedStorageSize);
            Base::operator()(main_params, smem, [&] {
                // Share the JIT-time remainder with the column rotation.
                if (blockIdx.x >= Output::kPrefetchCols * Factor) return;
                typename TailMainloop::Params args{params.mainloop.ptr_A, main_params.mainloop.dA,
                    params.mainloop.ptr_B, main_params.mainloop.dB,
                    params.mainloop.ptr_scale_A, params.mainloop.ptr_scale_B};
                const auto rows = main_params.scheduler.shape_m;
                const auto problem = make_shape(rows, uint32_t(32768), uint32_t(1280), 1u);
                const auto coord = make_coord(blockIdx.x % Factor, blockIdx.x / Factor, _, 0);
                TailMainloop mainloop(args, take<0, 3>(problem));
                auto loads = mainloop.load_init(problem, coord, args, rows, 0, 0, args.ptr_A, args.ptr_B);
                mainloop.prefetch_initial_stages(loads, int(threadIdx.x), smem + offset);
            });
            smem += offset;
        } else {
            Base::operator()(main_params, smem);
        }

        Schedule mapping(main_params.scheduler);
        const uint32_t remaining = mapping.num_blocks % gridDim.x;
        const uint32_t split = (mapping.num_blocks - mapping.full_limit) * Factor;
        constexpr uint32_t cols = 32768 / BN;
        const uint32_t end = split + cols;
        uint32_t tile = blockIdx.x;
        bool loaded = false;
        if constexpr (ShortTail) {
            // When the last full-size wave was not split, start the short
            // row on the workers that had one fewer full-size tile.
            if (!split) tile = (tile + gridDim.x - remaining) % gridDim.x;
        } else if (!remaining || remaining * Factor > gridDim.x || blockIdx.x >= remaining * Factor) {
            return;
        }

        do {
            uint32_t m = main_params.scheduler.shape_m / TM;
            uint32_t n = (tile - split + cols - gridDim.x) % cols;
            if (!ShortTail || tile < split) {
                uint32_t original_m;
                mapping.map_work(mapping.num_blocks - remaining + tile / Factor, original_m, n);
                m = original_m * Factor + (tile & (Factor - 1));
            }
            const uint32_t M = params.scheduler.shape_m;
            const uint32_t N = main_params.scheduler.shape_n;
            const uint32_t K = main_params.scheduler.shape_k;
            if (m * TM >= M) return;

            typename TailMainloop::Params args{params.mainloop.ptr_A, main_params.mainloop.dA,
                params.mainloop.ptr_B, main_params.mainloop.dB,
                params.mainloop.ptr_scale_A, params.mainloop.ptr_scale_B};
            const auto problem = make_shape(M, N, K, uint32_t(1));
            const auto coord = make_coord(m, n, _, 0);
            TailMainloop mainloop(args, take<0, 3>(problem));
            auto loads = mainloop.load_init(problem, coord, args, M, 0, 0, args.ptr_A, args.ptr_B);
            auto gA = get<0>(loads);
            auto gB = get<1>(loads);
            const auto residue = make_tuple(int(M) - int(m) * TM, int(N) - int(n) * BN,
                                            int(K) - size<1>(gA) * size<2>(gA));
            TiledMma mma;
            auto accum = make_fragment_like<typename Output::ElementCompute>(
                partition_fragment_C(mma, take<0, 2>(TailShape{})));
            clear(accum);
            if constexpr (ShortTail) {
                auto prefetch = [&] {
                    const uint32_t next = tile + gridDim.x;
                    if (next >= end) return;
                    // Split work fits in one wave. All subsequent tiles are
                    // on the final partial row, with the original M bound.
                    auto coord_next = make_coord(main_params.scheduler.shape_m / TM,
                                                 (next - split + cols - gridDim.x) % cols, _, 0);
                    auto inputs = mainloop.load_init(problem, coord_next, args, M, 0, 0, args.ptr_A, args.ptr_B);
                    mainloop.prefetch_initial_stages(inputs, int(threadIdx.x), smem);
                    loaded = true;
                };
                mainloop(accum, loads, accum, make_coord_iterator(shape<2>(gA)), size<2>(gA),
                         residue, int(threadIdx.x), smem, loaded, prefetch);
            } else {
                mainloop(accum, loads, accum, make_coord_iterator(shape<2>(gA)), size<2>(gA),
                         residue, int(threadIdx.x), smem, Output::kSingleTile);
            }

            typename TailOutput::Params output{params.epilogue.ptr_C, params.epilogue.dC,
                params.epilogue.ptr_D, params.epilogue.dD,
                params.epilogue.positions, params.epilogue.angles,
                params.epilogue.ptr_index};
            TailOutput epilogue(output, *reinterpret_cast<typename TailOutput::SharedStorage*>(smem));
            epilogue(problem, TailShape{}, coord, accum, mma, residue, int(threadIdx.x), smem);
            tile += gridDim.x;
        } while (ShortTail && tile < end);
    }
};

template<class ProblemShape, class Mainloop, class Output, class Scheduler>
using ShortTailKernel = TailKernel<ProblemShape, Mainloop, Output, Scheduler, 2, true>;

template<class ProblemShape, class Mainloop, class Output, class Scheduler>
using TailKernel2 = TailKernel<ProblemShape, Mainloop, Output, Scheduler, 2>;

template<class ProblemShape, class Mainloop, class Output, class Scheduler>
using TailKernel4 = TailKernel<ProblemShape, Mainloop, Output, Scheduler, 4>;
} // namespace deep_gemm::q_b_detail
