#pragma once

#include <deep_gemm/epilogue/fp4_epilogue_silu_and_mul_post_quant.cuh>

namespace cutlass::epilogue::collective {

// Register counterpart of EpilogueSiluAndMulPostQuant. W13 and its scales
// must use [iteration, pair, lane, gate/up] within each 64-column group.
// The mainloop assigns four consecutive N atoms to the same warp.
template <
  class StrideC_,
  class StrideD_,
  class ThreadEpilogueOp_,
  class EpilogueSchedule_,
  bool IsAlignedN = false,
  bool kApplySwigluLimit = false,
  deep_gemm::EpilogueType kEpilogueVariant = deep_gemm::EpilogueType::SiluAndMulPostQuantFp4,
  class ActivationOp = deep_gemm::GatedActivationOp<
      kEpilogueVariant == deep_gemm::EpilogueType::SiluAndMulStepPostQuantFp4
          ? deep_gemm::GatedActivation::SwiGLUStep : deep_gemm::GatedActivation::SwiGLU,
      kApplySwigluLimit>
>
class EpilogueSiluAndMulPostQuantRegister
    : public DefaultEpilogueNoTsm<StrideC_, StrideD_, ThreadEpilogueOp_, EpilogueSchedule_, IsAlignedN> {
public:
  using Base = DefaultEpilogueNoTsm<StrideC_, StrideD_, ThreadEpilogueOp_, EpilogueSchedule_, IsAlignedN>;
  using typename Base::SharedStorage;
  using typename Base::EpilogueSchedule;
  using typename Base::ElementAccumulator;
  using Base::kIsAlignedN;

  // Keep the D/SFD strides, activation parameters and host ABI identical.
  using SharedEpilogue = EpilogueSiluAndMulPostQuant<
      StrideC_, StrideD_, ThreadEpilogueOp_, EpilogueSchedule_, IsAlignedN,
      kApplySwigluLimit, kEpilogueVariant, ActivationOp>;
  using Arguments = typename SharedEpilogue::Arguments;
  using Params = typename SharedEpilogue::Params;

  static constexpr size_t get_shared_storage_size(int, int) { return 0; }

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(
      ProblemShape const& problem, Arguments const& args, void* workspace) {
    return SharedEpilogue::to_underlying_arguments(problem, args, workspace);
  }

  CUTLASS_HOST_DEVICE
  EpilogueSiluAndMulPostQuantRegister(Params const& args, SharedStorage const& storage = SharedStorage())
      : Base(args, storage), params(args) {}

  // Four adjacent lanes own one 32-value MXFP4 group. Each lane packs
  // its eight contiguous values into one word, with even columns low.
  static CUTLASS_DEVICE uint32_t downcast_to_mxfp4(
      ElementAccumulator const (&values)[8], uint8_t& scale) {
    using namespace deep_gemm::epilogue::quant;
    uint32_t amax = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i)
      amax = cute::max(amax, __float_as_uint(fabsf(values[i])));
    amax = cute::max(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = cute::max(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t bits = mxfp4_scale_bits(amax);
    scale = static_cast<uint8_t>(bits >> 23);
    const float inv = mxfp4_inverse(bits);
    uint32_t word = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i)
      word |= uint32_t(fp4_pair(values[2 * i + 1] * inv, values[2 * i] * inv)) << (8 * i);
    return word;
  }

  template <bool IsNBoundary, class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
            class FrgEngine, class FrgLayout, class TiledMma, class ResidueMNK>
  CUTLASS_DEVICE void apply(
      ProblemShapeMNKL problem_shape_mnkl, BlockShapeMNK blk_shape_MNK, BlockCoordMNKL blk_coord_mnkl,
      cute::Tensor<FrgEngine, FrgLayout> const& accumulators, TiledMma tiled_mma,
      ResidueMNK residue_mnk, int thread_idx, char* smem_buf) {
    using namespace cute;
    static_assert(rank(ProblemShapeMNKL{}) == 4 && rank(BlockCoordMNKL{}) == 4);
    static_assert(is_static<BlockShapeMNK>::value && rank(BlockShapeMNK{}) == 3);
    using WarpLayout = typename TiledMma::ThrLayoutVMNK;
    constexpr int WarpsM = size<1>(WarpLayout{});
    constexpr int WarpsN = size<2>(WarpLayout{});
    constexpr int BlockM = get<0>(BlockShapeMNK{});
    constexpr int BlockN = get<1>(BlockShapeMNK{});
    constexpr int IterM = decltype(size<1>(accumulators))::value;
    static_assert(BlockM == WarpsM * IterM * 16 && BlockN == WarpsN * 64);
    static_assert(decltype(size<2>(accumulators))::value == 4);
    static_assert(deep_gemm::EpilogueTraits<kEpilogueVariant>::kOutElemsPerByte == 4);

    const int warp = thread_idx / 32, lane = thread_idx % 32;
    const int warp_n = warp / WarpsM;
    // Every supported N tail contains whole groups. Never mask a lane
    // participating in a shuffle, even on the last partial M fragment.
    if constexpr (IsNBoundary) {
      if (warp_n * 64 >= get<1>(residue_mnk)) return;
    }
    const int group = get<1>(blk_coord_mnkl) * WarpsN + warp_n;
    const int first_row = get<0>(blk_coord_mnkl) * BlockM;
    const auto batch = get<3>(blk_coord_mnkl);
    const auto n = get<1>(problem_shape_mnkl);
    const auto stride = detail::get_epilogue_stride<EpilogueSchedule>(params.dD);
    // dD counts pre-activation columns. 16 columns give one uint32_t.
    auto* d = reinterpret_cast<uint32_t*>(params.ptr_D);
    auto* sfd = reinterpret_cast<uint8_t*>(params.ptr_SFD);
    const int lane_in_group = lane % 4;
    const int base = (warp % WarpsM) * 16 + lane / 4;
    for_each(make_int_sequence<IterM>{}, [&](auto m) {
      for_each(make_int_sequence<2>{}, [&](auto half) {
        const int row = base + m * WarpsM * 16 + half * 8;
        if (row - lane / 4 >= get<0>(residue_mnk)) return;

        ElementAccumulator values[8];
        for_each(make_int_sequence<4>{}, [&](auto j) {
          for_each(make_int_sequence<2>{}, [&](auto h) {
            auto pair = accumulators(make_coord(_, half, h), m, j);
            constexpr int i = 2 * decltype(j)::value + decltype(h)::value;
            values[i] = ActivationOp::apply(pair(Int<0>{}), pair(Int<1>{}), params.activation);
          });
        });
        uint8_t scale;
        const uint32_t word = downcast_to_mxfp4(values, scale);
        if (row >= get<0>(residue_mnk)) return;
        const int64_t r = int64_t(first_row) + row;
        d[r * (get<0>(stride) / 16) + batch * (get<2>(stride) / 16) + group * 4 + lane_in_group] = word;
        if (lane_in_group == 0) {
          // Adjacent groups own separate bytes of one M-major scale pair.
          const int64_t pair_idx = int64_t(batch) * ((n + 127) / 128) + group / 2;
          const int64_t slot = pair_idx * params.shape_m + r;
          sfd[2 * slot + (group & 1)] = scale;
          if constexpr (IsNBoundary || BlockN == 64) {
            if ((n % 128) && group == n / 64 - 1) sfd[2 * slot + 1] = 0;
          }
        }
      });
    });
  }

  template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
            class FrgEngine, class FrgLayout, class TiledMma, class ResidueMNK>
  CUTLASS_DEVICE void operator()(
      ProblemShapeMNKL problem_shape_mnkl, BlockShapeMNK blk_shape_MNK, BlockCoordMNKL blk_coord_mnkl,
      cute::Tensor<FrgEngine, FrgLayout> const& accumulators, TiledMma tiled_mma,
      ResidueMNK residue_mnk, int thread_idx, char* smem_buf) {
    if constexpr (!kIsAlignedN) {
      if (cute::get<1>(residue_mnk) < cute::get<1>(blk_shape_MNK)) {
        apply<true>(problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl, accumulators, tiled_mma,
                    residue_mnk, thread_idx, smem_buf);
        return;
      }
    }
    apply<false>(problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl, accumulators, tiled_mma,
                 residue_mnk, thread_idx, smem_buf);
  }

private:
  Params params;
};

} // namespace cutlass::epilogue::collective
