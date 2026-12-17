#pragma once

#include <deep_gemm/impls/ppu0015_fp8_q_b_epilogue.cuh>

namespace deep_gemm::q_b_detail {
using namespace cute;

// Complete full grid rounds first. A small remaining wave is split along M
// inside the same launch, while retaining the original K accumulation order.
template<class Scheduler, int Factor>
struct FullRoundsScheduler : Scheduler {
    using Params = typename Scheduler::Params;
    uint32_t full_limit;

    CUTLASS_DEVICE explicit FullRoundsScheduler(Params const& params) : Scheduler(params) {
        const uint32_t remaining = this->num_blocks % gridDim.x;
        full_limit = this->num_blocks -
            ((remaining && remaining * Factor <= gridDim.x) ? remaining : 0);
    }

    CUTLASS_DEVICE bool fetch_next_work(uint32_t& m, uint32_t& n) {
        if (this->current_iter * gridDim.x + blockIdx.x >= full_limit) {
            m = this->num_aligned_m_blocks;
            n = this->num_n_blocks;
            return false;
        }
        return Scheduler::fetch_next_work(m, n);
    }
};

template<class ProblemShape, class Mainloop, class Output, class Scheduler,
         int TailFactor = (Output::kNativeQ8 ? 2 : 4)>
class TailKernel : public cutlass::gemm::kernel::DenseGemmKernel<
    ProblemShape, Mainloop, Output,
    FullRoundsScheduler<Scheduler, TailFactor>, true> {
    static constexpr int Factor = TailFactor;
    static_assert(Factor == 2 || Factor == 4, "Q_B tail splitting requires Factor 2 or 4");
    using Base = cutlass::gemm::kernel::DenseGemmKernel<ProblemShape, Mainloop, Output,
        FullRoundsScheduler<Scheduler, Factor>, true>;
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
    using TailOutput = Epilogue<Output::kNativeQ8, true, TM, BN, Output::kSplitIndex>;

public:
    using Params = typename Base::Params;

    CUTLASS_DEVICE void operator()(Params const& params, char* smem) {
        static_assert(BM == 256 && BN == 256 && BK == 128,
                      "Q_B tail splitting requires the measured canonical geometry");
        static_assert(sizeof(typename TailMainloop::SharedStorage) <= Base::SharedStorageSize);
        Base::operator()(params, smem);

        Scheduler mapping(params.scheduler);
        const uint32_t remaining = mapping.num_blocks % gridDim.x;
        if (!remaining || remaining * Factor > gridDim.x || blockIdx.x >= remaining * Factor)
            return;
        uint32_t original_m, n;
        mapping.get_swizzled_block_idx(mapping.num_aligned_m_blocks,
            mapping.num_blocks - remaining + blockIdx.x / Factor, original_m, n);
        const uint32_t m = original_m * Factor + (blockIdx.x & (Factor - 1));
        const uint32_t M = params.scheduler.shape_m;
        const uint32_t N = params.scheduler.shape_n;
        const uint32_t K = params.scheduler.shape_k;
        if (m * TM >= M) return;

        typename TailMainloop::Params args{params.mainloop.ptr_A, params.mainloop.dA,
            params.mainloop.ptr_B, params.mainloop.dB,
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
        mainloop(accum, loads, accum, make_coord_iterator(shape<2>(gA)), size<2>(gA),
                 residue, int(threadIdx.x), smem);

        typename TailOutput::Params output{params.epilogue.ptr_C, params.epilogue.dC,
            params.epilogue.ptr_D, params.epilogue.dD,
            params.epilogue.positions, params.epilogue.angles,
            params.epilogue.ptr_index};
        TailOutput epilogue(output, *reinterpret_cast<typename TailOutput::SharedStorage*>(smem));
        epilogue(problem, TailShape{}, coord, accum, mma, residue, int(threadIdx.x), smem);
    }
};

template<class ProblemShape, class Mainloop, class Output, class Scheduler>
using TailKernel2 = TailKernel<ProblemShape, Mainloop, Output, Scheduler, 2>;

template<class ProblemShape, class Mainloop, class Output, class Scheduler>
using TailKernel4 = TailKernel<ProblemShape, Mainloop, Output, Scheduler, 4>;
} // namespace deep_gemm::q_b_detail
