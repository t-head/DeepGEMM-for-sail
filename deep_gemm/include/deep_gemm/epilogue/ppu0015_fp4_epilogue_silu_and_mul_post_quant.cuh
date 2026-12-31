#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/epilogue/collective/detail.hpp>
#include <cutlass/epilogue/collective/default_epilogue.hpp>

#include <cute/tensor.hpp>
#include <cute/numeric/numeric_types.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/epilogue/epilogue_traits.cuh>
#include <deep_gemm/epilogue/gated_activation.cuh>
#include <deep_gemm/epilogue/activation_quant_ops.cuh>

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass {
namespace epilogue {
namespace collective {

/////////////////////////////////////////////////////////////////////////////////////////////////

/// Applies an element wise operation to all elements within the fragment
/// and writes them out to destination storage.
template <
  class StrideC_,
  class StrideD_,
  class ThreadEpilogueOp_,
  class EpilogueSchedule_,
  bool IsAlignedN = false, // ProblemN % blockN == 0, used for deepgemm
  bool kApplySwigluLimit = false,
  deep_gemm::EpilogueType kEpilogueVariant = deep_gemm::EpilogueType::SiluAndMulPostQuantFp4,
  class ActivationOp = deep_gemm::GatedActivationOp<
      kEpilogueVariant == deep_gemm::EpilogueType::SiluAndMulStepPostQuantFp4
          ? deep_gemm::GatedActivation::SwiGLUStep : deep_gemm::GatedActivation::SwiGLU,
      kApplySwigluLimit>,
  int StaticN = 0
>
class EpilogueSiluAndMulPostQuant: public DefaultEpilogueNoTsm<StrideC_, StrideD_, ThreadEpilogueOp_, EpilogueSchedule_, IsAlignedN>{
public:
  // Base class alias
  using Base = DefaultEpilogueNoTsm<StrideC_, StrideD_, ThreadEpilogueOp_, EpilogueSchedule_, IsAlignedN>;
  using typename Base::SharedStorage;
  using typename Base::EpilogueSchedule;
  using typename Base::ThreadEpilogueOp;
  using typename Base::ElementAccumulator;
  using typename Base::FragmentAccumulator;
  using Base::kIsAlignedN;

  using VectorTypeOutputScale = Array<uint8_t, 2>;
  static constexpr int TSM_PADDING = 4; // padding 1 float for bankconflict

  static constexpr size_t get_shared_storage_size(int block_m, int block_n) {
    return size_t(block_m) * (block_n / 2 + TSM_PADDING) * sizeof(ElementAccumulator);
  }

  struct Arguments : Base::Arguments {
    uint16_t* ptr_SFD = nullptr;
    uint32_t shape_m = 0;
    typename ActivationOp::Params activation{};
  };
  using Params = Arguments;

  //
  // Methods
  //

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(
      [[maybe_unused]] ProblemShape const& _,
      Arguments const& args,
      [[maybe_unused]] void* workspace) {
    return args;
  }

  // Note: assumed that params_ are cutted by compiler for Base class initialization.
  CUTLASS_HOST_DEVICE
  EpilogueSiluAndMulPostQuant(Params const& params_, SharedStorage const& shared_storage = SharedStorage())
      : DefaultEpilogueNoTsm<StrideC_, StrideD_, ThreadEpilogueOp_, EpilogueSchedule_, IsAlignedN>(params_, shared_storage), params(params_), epilogue_op(params_.thread) { }


  // `smem_act_tensor_ptr` is already advanced to the row of the current step_m, so all the
  // tsm offsets here are compile-time constants and no per-step address math is emitted.
  template<
    int WARP_ITER_NUM_N,
    int QUANT_LAYOUT_STRIDE_WARP_ITER_N
  >
  static CUTLASS_DEVICE void downcast_to_mxfp4(
    const float* smem_act_tensor_ptr,
    ElementAccumulator *rC,
    uint32_t *scale_bits_u32,
    uint8_t *val_2f4_packeds,
    VectorTypeOutputScale *scale_e8m0s
  ) {
    // 0. read val from tsm to vreg
    cute::for_each(make_int_sequence<WARP_ITER_NUM_N>{}, [&](auto step_n) {
      constexpr uint32_t offset = step_n * QUANT_LAYOUT_STRIDE_WARP_ITER_N;
      rC[step_n] = smem_act_tensor_ptr[offset];
    });

    // 1. calculate amax inner group by __reduce_max_sync
    cute::for_each(make_int_sequence<WARP_ITER_NUM_N>{}, [&](auto step_n) {
      auto val_u32 = __float_as_uint(fabsf(rC[step_n]));
      scale_bits_u32[step_n] = __reduce_max_sync(0xffffffff, val_u32);
    });

    // Preserve the original E8M0 rounding and output layout.
    cute::for_each(make_int_sequence<WARP_ITER_NUM_N>{}, [&](auto step_n) {
      scale_bits_u32[step_n] = deep_gemm::epilogue::quant::mxfp4_scale_bits(scale_bits_u32[step_n]);
    });

    // 4. calculate scales-1: remove mantissa and do quant
    cute::for_each(make_int_sequence<WARP_ITER_NUM_N>{}, [&](auto step_n) {
      unsigned scale_exp_bit = scale_bits_u32[step_n] & 0x7F800000u; // + 1 and remove mantissa

      // save e8m0 scale into vreg for tsm.st
      constexpr int scale_step = step_n / 2;
      constexpr int scale_step_offset = step_n % 2;
      scale_e8m0s[scale_step][scale_step_offset] = (uint8_t)(scale_exp_bit >> 23);

      // equal to 1 / __uint_as_float(scale_exp_bits)
      // exponent << 23 termed as 2 ^ (exponent - 127)
      // we want 2 ^ (127 - exponent) which means exponent^{'} is (127 - exponent) + 127
      // bits: exponent^{'} << 23 = (254 - exponent) << 23 = 254 << 23 - exponent << 23
      float scale_inv = deep_gemm::epilogue::quant::mxfp4_inverse(scale_exp_bit);

      // do quant
      auto val_quanted_tXv0 = rC[step_n] * scale_inv;
      auto val_quanted_tXv0_adjecent = __shfl_xor_sync(0xffffffff, val_quanted_tXv0, 1);
      val_2f4_packeds[step_n] = deep_gemm::epilogue::quant::fp4_pair(val_quanted_tXv0_adjecent, val_quanted_tXv0);
    });
  }

  // IsNBoundary: whether this block is cutted along the N coord (ProblemN % BlockN != 0).
  // The M coord boundary is folded into the quant loop trip count instead of being a template
  // arg, so boundary and non-boundary blocks share a single instantiation. That keeps the
  // instruction footprint of the epilogue small (it is instruction fetch bound).
  template<
    bool IsNBoundary,
    class ScaleLayout = void,
    class ProblemShapeMNKL,
    class BlockShapeMNK,
    class BlockCoordMNKL,
    class FrgEngine, class FrgLayout,
    class TiledMma,
    class ResidueMNK
  >
  CUTLASS_DEVICE void
  apply(
      ProblemShapeMNKL problem_shape_mnkl,
      BlockShapeMNK blk_shape_MNK,
      BlockCoordMNKL blk_coord_mnkl,
      cute::Tensor<FrgEngine, FrgLayout> const& accumulators,
      TiledMma tiled_mma,
      ResidueMNK residue_mnk,
      int thread_idx,
      char* smem_buf)
  {
    using namespace cute;
    using X = Underscore;

    static_assert(cute::rank(ProblemShapeMNKL{}) == 4, "ProblemShapeMNKL must be rank 4");
    static_assert(is_static<BlockShapeMNK>::value, "ThreadBlock tile shape must be static");
    static_assert(cute::rank(BlockShapeMNK{}) == 3, "BlockShapeMNK must be rank 3");
    static_assert(cute::rank(BlockCoordMNKL{}) == 4, "BlockCoordMNKL must be rank 4");

    // Separate out problem shape for convenience
    auto M = get<0>(problem_shape_mnkl);
    auto N = get<1>(problem_shape_mnkl);
    auto L = get<3>(problem_shape_mnkl);

    using ThrLayoutVMNK = typename TiledMma::ThrLayoutVMNK;
    // WARP_ON_M * WARP_ITER_M_NUM * 16(means 8 threads * 2(mma_m) values) = BlockM
    // WARP_ON_N * WARP_ITER_N_NUM * 16(means 4 threads * 2(mma_n) * 2 values) = BlockN
    static constexpr int WARP_ON_M = size<1>(ThrLayoutVMNK{});
    static constexpr int WARP_ON_N = size<2>(ThrLayoutVMNK{});
    static constexpr int WARP_ITER_M_NUM = decltype(size<1>(accumulators))::value;
    static constexpr int WARP_ITER_N_NUM = decltype(size<2>(accumulators))::value;

    int warp_idx = cutlass::canonical_warp_idx_sync();
    int lane_idx = thread_idx % 32;
    int warp_m_idx = warp_idx % WARP_ON_M;
    int warp_n_idx = warp_idx / WARP_ON_M;

    //  BlockM, BlockN and BlockK are static vals, but M/N/N are not;
    auto BlockM = get<0>(blk_shape_MNK);
    auto BlockN = get<1>(blk_shape_MNK);
    auto BlockK = get<2>(blk_shape_MNK);
    constexpr bool IsBlockN64 = (BlockN == 64); // BlockN64 will only has one e8m0 scale in a tile;

    auto stride_d = detail::get_epilogue_stride<EpilogueSchedule>(params.dD);

    // Represent the full output tensor; gC(bias) is not supported;
    Tensor mD_mnl = make_tensor(make_gmem_ptr(params.ptr_D), make_shape(M,N,L), stride_d);                 // (m,n,l)
    Tensor gD_mnl = local_tile(mD_mnl, blk_shape_MNK, make_coord(_,_,_), Step<_1,_1, X>{});    // (BLK_M,BLK_N,m,n,l)

    // Slice to get the tile this CTA is responsible for
    auto [m_coord, n_coord, k_coord, l_coord] = blk_coord_mnkl;
    Tensor gD = gD_mnl(_,_,m_coord,n_coord,l_coord);                                                 // (BLK_M,BLK_N)

    constexpr int kOutElemsPerByte = deep_gemm::EpilogueTraits<deep_gemm::EpilogueType::SiluAndMulPostQuantFp4>::kOutElemsPerByte;
    auto gD_ptr = params.ptr_D + (cute::raw_pointer_cast(gD.data()) - params.ptr_D) / kOutElemsPerByte;

    // Partition source and destination tiles to match the accumulator partitioning
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCgD = thr_mma.partition_C(gD);                                       // (VEC,THR_M,THR_N)

    // 0. The result of activation function tensor Layout for tsm.st: 
    // ((WARP_ITER_M_NUM, WARP_ON_M, (2, 8)), (WARP_ITER_N_NUM, WARP_ON_N, (2, 4))), RowMajor with padding in row
    constexpr int BlockNAct = BlockN / 2; // Row length for silu_and_mul

#if DG_MEGAMOE_L1_REGISTER_QUANT
    // Requires contiguous 64-column N ownership in the L1 MMA and SFB loads.
    // One quartet of lanes now covers one complete 32-value MXFP4 group.
    static_assert(!IsNBoundary && StaticN % 128 == 0 && kOutElemsPerByte == 4);
    static_assert(16 * WARP_ON_M * WARP_ITER_M_NUM == BlockM && 64 * WARP_ON_N == BlockN && WARP_ITER_N_NUM == 4);
    static_assert(decltype(size<1>(shape<0>(accumulators)))::value == 2 &&
                  decltype(size<2>(shape<0>(accumulators)))::value == 2);
    const int c = lane_idx & 3;
    const int valid = get<0>(residue_mnk);
    // Reuse both lane bases across the unrolled row groups.
    static_assert(StaticN > 0 && StaticN % kOutElemsPerByte == 0);
    constexpr int row_bytes = StaticN / kOutElemsPerByte;
    // Select 0x6240/0x3715 and 0x5140/0x3726 from the two lane bits.
    const uint32_t sel1 = 0x6240u - (c & 1) * 0x2b2bu;
    const uint32_t sel2 = 0x5140u - (c & 2) * 0x0d0du;
    const int lane_row = 16 * warp_m_idx + lane_idx / 4;
    auto* out = gD_ptr + lane_row * row_bytes + warp_n_idx * 16;
    // Index the scale pair by the global 32-value group, even across CTA boundaries.
    const int group = n_coord * WARP_ON_N + warp_n_idx;
    auto* sf = params.ptr_SFD + m_coord * BlockM +
               (group / 2) * int64_t(params.shape_m);
    auto* scale = reinterpret_cast<uint8_t*>(sf + lane_row) + (group & 1);
    cute::for_each(make_int_sequence<WARP_ITER_M_NUM>{}, [&](auto im) {
      cute::for_each(make_int_sequence<2>{}, [&](auto mm) {
        const int first_row = 16 * WARP_ON_M * im + 16 * warp_m_idx + 8 * mm;
        if (first_row >= valid) return;  // uniform; predicate only stores for partial rows
        const int row = first_row + lane_idx / 4;
        float v[8], g[8], up[8], sig[8];
        cute::for_each(make_int_sequence<4>{}, [&](auto in) {
          cute::for_each(make_int_sequence<2>{}, [&](auto mn) {
            const auto& pair = *reinterpret_cast<const FragmentAccumulator*>(
                accumulators(make_coord(_, mm, mn), im, in).data());
            const int i = 2 * in + mn;
            g[i] = ActivationOp::prepare_gate(pair[0], params.activation);
            sig[i] = ActivationOp::sigmoid(g[i], params.activation);
            up[i] = pair[1];
          });
        });
        uint32_t pks[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          auto s = ActivationOp::gate_times_sigmoid(g[j], sig[j], params.activation);
          v[j] = ActivationOp::multiply_up(s, up[j], params.activation);
          pks[j] = __float_as_uint(fabsf(v[j]));
        }
        uint32_t peak = max(max(max(pks[0],pks[1]),max(pks[2],pks[3])),
                            max(max(pks[4],pks[5]),max(pks[6],pks[7])));
        peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
        peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
        const uint32_t bits = deep_gemm::epilogue::quant::mxfp4_scale_bits(peak);
        const float inv = deep_gemm::epilogue::quant::mxfp4_inverse(bits);
        uint32_t p = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          p |= uint32_t(deep_gemm::epilogue::quant::fp4_pair(v[2*j+1] * inv, v[2*j] * inv)) << (8*j);

        // Transpose four lanes of four bytes. Each byte still holds two
        // values four columns apart, so deinterleave the nibbles locally.
        uint32_t q = __byte_perm(p, __shfl_xor_sync(0xffffffffu, p, 1), sel1);
        const uint32_t swap = (q ^ (q >> 4)) & 0x00f000f0u;
        q ^= swap ^ (swap << 4);
        const uint32_t u = __byte_perm(q, __shfl_xor_sync(0xffffffffu, q, 2), sel2);
        if (row < valid) {
          constexpr int delta = 16 * WARP_ON_M * decltype(im)::value + 8 * decltype(mm)::value;
          reinterpret_cast<uint32_t*>(out + delta * row_bytes)[c] = u;
          if (c == 0)
            scale[delta * sizeof(*sf)] = uint8_t(bits >> 23);
        }
      });
    });
    return;
#endif
    constexpr int act_layout_stride_mma_n = 4;  // across 4 threads T0/T1/T2/T3
    constexpr int act_layout_stride_warp_n = 8; // 8 values in each warp row
    constexpr int act_layout_stride_warp_iter_n = WARP_ON_N * act_layout_stride_warp_n; // across tiled_mma_m
    constexpr int act_layout_stride_thread_m = BlockNAct + TSM_PADDING; // across a row, add padding;
    constexpr int act_layout_stride_mma_m = act_layout_stride_thread_m * 8; // across mma_m, 8 threads T0/T4/.../T28
    constexpr int act_layout_stride_warp_m = 2 * act_layout_stride_mma_m; //across a warp col, 2 groups * 8 threads;
    constexpr int act_layout_stride_warp_iter_m = WARP_ON_M * act_layout_stride_warp_m;

    auto smem_act_tensor_ptr = reinterpret_cast<float*>(smem_buf);

    static_assert(is_static<FrgLayout>::value, "Accumulator layout must be static");
    CUTE_STATIC_ASSERT_V(size(tCgD) == size(accumulators),
        "Accumulator count must have the same destination element count.");

    static constexpr int MMA_M = decltype(size<1>(shape<0>(accumulators)))::value;
    static constexpr int MMA_N = decltype(size<2>(shape<0>(accumulators)))::value;
    // Each activation step covers 16 M rows per warp.
    constexpr int act_rows_per_warp_m = act_layout_stride_warp_m / act_layout_stride_thread_m;
    constexpr int act_rows_per_warp_iter_m = act_layout_stride_warp_iter_m / act_layout_stride_thread_m;
    int warp_base_offset = warp_m_idx * act_layout_stride_warp_m + (lane_idx / 4) * act_layout_stride_thread_m + warp_n_idx * act_layout_stride_warp_n + (lane_idx % 4); // * act_layout_stride_thread_n=1
    auto smem_act_tensor_ptr_per_lane = smem_act_tensor_ptr + warp_base_offset;
    const int act_rows_left = get<0>(residue_mnk) - warp_m_idx * act_rows_per_warp_m;
    cute::for_each(make_int_sequence<WARP_ITER_M_NUM>{}, [&](auto warp_iter_m) {
      // Skip 16-row groups wholly beyond M.
      if (warp_iter_m * act_rows_per_warp_iter_m >= act_rows_left) return;
      cute::for_each(make_int_sequence<MMA_M>{}, [&](auto mma_m) {
        auto for_each_fragment = [&](auto visit) {
          cute::for_each(make_int_sequence<WARP_ITER_N_NUM>{}, [&](auto warp_iter_n) {
            cute::for_each(make_int_sequence<MMA_N>{}, [&](auto mma_n) {
              const auto* input = reinterpret_cast<const FragmentAccumulator*>(
                  accumulators(make_coord(_, mma_m, mma_n), warp_iter_m, warp_iter_n).data());
              constexpr int act_offset = warp_iter_m * act_layout_stride_warp_iter_m + mma_m * act_layout_stride_mma_m
                                       + warp_iter_n * act_layout_stride_warp_iter_n + mma_n * act_layout_stride_mma_n;
              visit(warp_iter_n, mma_n, *input, smem_act_tensor_ptr_per_lane[act_offset]);
            });
          });
        };

        if constexpr (ActivationOp::kKind == deep_gemm::GatedActivation::SiTU) {
          for_each_fragment([&](auto, auto, const auto& input, auto& output) {
            output = ActivationOp::apply(input[0], input[1], params.activation);
          });
        } else {
          // Issue all sigmoids before the dependent multiplies.
          ElementAccumulator sigmoid_accums[WARP_ITER_N_NUM][MMA_N];
          ElementAccumulator mul_accums[WARP_ITER_N_NUM][MMA_N];
          for_each_fragment([&](auto warp_iter_n, auto mma_n, const auto& input, auto&) {
            const auto gate = ActivationOp::prepare_gate(input[0], params.activation);
            if constexpr (kApplySwigluLimit)
              mul_accums[warp_iter_n][mma_n] = gate;
            sigmoid_accums[warp_iter_n][mma_n] = ActivationOp::sigmoid(gate, params.activation);
          });
          for_each_fragment([&](auto warp_iter_n, auto mma_n, const auto& input, auto&) {
            const auto gate = kApplySwigluLimit ? mul_accums[warp_iter_n][mma_n] : input[0];
            mul_accums[warp_iter_n][mma_n] = ActivationOp::gate_times_sigmoid(
                gate, sigmoid_accums[warp_iter_n][mma_n], params.activation);
          });
          for_each_fragment([&](auto warp_iter_n, auto mma_n, const auto& input, auto& output) {
            output = ActivationOp::multiply_up(mul_accums[warp_iter_n][mma_n], input[1], params.activation);
          });
        }
      });
    });

    // 1. The input of Quantizationg tensor Layout TV for tsm.ld:
    // ((WARP_ITER_M_NUM, WARP_NUM), (WARP_ITER_N_NUM, 32))
    constexpr int WARP_NUM = WARP_ON_M * WARP_ON_N;
    constexpr int WARP_ITER_NUM_M = cute::ceil_div(BlockM, WARP_NUM); // WARP_NUM always less than BlockM
    constexpr int WARP_ITER_NUM_N = cute::ceil_div(BlockNAct, 32); // BlockNAct >= 32 and BlockNAct % 32 = 0
    // constexpr int quant_layout_stride_thread_n = 1;
    constexpr int quant_layout_stride_warp_iter_n = 32;
    constexpr int quant_layout_stride_warp_m = BlockNAct + TSM_PADDING;
    constexpr int quant_layout_stride_warp_iter_m = WARP_NUM * quant_layout_stride_warp_m;

    // 2. The result of Quantization tensor Layout for vmem.st
    constexpr int out_quant_layout_stride_warp_iter_n = 16; // 32 values would be packed into 16 uint8
    int out_quant_layout_stride_warp_m = N / kOutElemsPerByte;  // N must be divideable by 4.
    int out_quant_layout_stride_warp_iter_m = WARP_NUM * out_quant_layout_stride_warp_m;

    // 3.1 construct Scale Tensor Layout for tsm.st(Put here to cover the tsm.st latency)
    constexpr int BlockSFN = IsBlockN64 ? 1 : BlockN / Int<128>{};  // 64 means 4(kOutElemsPerByte) * 16(16 u8)
    int SFM = params.shape_m;  // use max_m for groupedMasked and total_m for groupedNoPad because SF is M/N Major
    int SFN = cute::ceil_div(N / kOutElemsPerByte, 32); // assume SFN is padding for u16

    auto gSFD_mnl_layout = make_layout(make_shape(SFM, SFN, L), make_stride(_1{}, SFM, SFM * SFN));
    Tensor mSFD_mnl = make_tensor(make_gmem_ptr(params.ptr_SFD), gSFD_mnl_layout);
    Tensor gSFD_mnl = local_tile(mSFD_mnl, make_shape(Int<BlockM>{}, Int<BlockSFN>{}, Int<BlockK>{}), make_coord(_,_, _), Step<_1,_1, X>{});    // (BLK_M,BlockSFN,m,n,l)
    auto n_coord_ = n_coord;
    if constexpr (IsBlockN64) {
      n_coord_ /= 2; // to find the u16 base ptr offset of uint8 e8m0 scale;
    }
    if constexpr (!cute::is_same_v<ScaleLayout, void>)
      n_coord_ = ScaleLayout::word_index(n_coord);
    Tensor gSFD = gSFD_mnl(_,_,m_coord,n_coord_,l_coord);
    auto gSFD_ptr = cute::raw_pointer_cast(gSFD.data());
    int parity = n_coord & 1;
    // When BlockN == 64 and ceil(N / 64) is odd, the high byte of the last uint16 scale slot in a
    // row belongs to no tile. Let the last (even n_coord) tile zero it so that the output does not
    // depend on how the caller allocated out_scale.
    const bool pad_hi_byte = IsBlockN64 && (parity == 0) && ((n_coord + 1) * BlockN >= N);

    // copy thread layout is (WARP, 32):(32, 1)
    // each warp traverse in rows T0V0, T1V0, ..., T31V0
    constexpr int SCALE_WARP_ITER_NUM_N = deep_gemm::math::ceil_div(WARP_ITER_NUM_N, 2);
    int warp_offset_base = warp_idx * quant_layout_stride_warp_m + lane_idx;
    auto smem_act_tensor_ptr_read_per_lane = smem_act_tensor_ptr + warp_offset_base;
    int out_warp_offset_base = warp_idx * out_quant_layout_stride_warp_m + (lane_idx / 2);
    auto gD_ptr_per_lane = gD_ptr + out_warp_offset_base;
    int out_lane_offset_base = (lane_idx / 2);

    // 4. Each warp owns the rows [warp_idx, residue_m) with a stride of WARP_NUM, so the M
    // boundary predicate is monotonic along step_m and can be folded into a trip count. That
    // removes one taken branch per unrolled step and lets the body be emitted only once.
    const int rows_left = get<0>(residue_mnk) - warp_idx;
    const int num_iter_m = rows_left <= 0 ? 0 : min(WARP_ITER_NUM_M, cute::ceil_div(rows_left, WARP_NUM));

    // 4.1 store predicates are loop invariant along M, hoist them out of the quant loop
    const bool is_store_lane = (lane_idx % 2 == 0);
    bool store_val_preds[WARP_ITER_NUM_N];
    bool store_scale_preds[SCALE_WARP_ITER_NUM_N];
    cute::for_each(make_int_sequence<WARP_ITER_NUM_N>{}, [&](auto step_n) {
      if constexpr (IsNBoundary) {
        constexpr int out_offset_ = step_n * out_quant_layout_stride_warp_iter_n;
        store_val_preds[step_n] = is_store_lane && ((out_offset_ + out_lane_offset_base) < (get<1>(residue_mnk) / 4));
      } else {
        store_val_preds[step_n] = is_store_lane;
      }
    });
    // The scale residue predicates below are uint16 slot granular: a slot packs 2 uint8 e8m0 scales,
    // that is 2 * 32(quant group) * 2(silu_and_mul) = 128 output columns. `residue_n` is a multiple
    // of 64, so it can end in the middle of a slot: the high scale is then out of range and has to
    // be zeroed out, as the reference pads it with zero.
    static_assert(!(IsBlockN64 && IsNBoundary),
                  "BlockN == 64 must imply an aligned N: a uint16 scale slot then covers 64 output "
                  "columns instead of 128, which would break the residue predicates below.");
    uint16_t store_scale_masks[SCALE_WARP_ITER_NUM_N];
    cute::for_each(make_int_sequence<SCALE_WARP_ITER_NUM_N>{}, [&](auto step_n_scale) {
      // BlockN=64 always means IsAlignedN is TRUE
      if constexpr (IsNBoundary) {
        // Only for BlockN >= 128
        constexpr int last_step_n_scale_offset = step_n_scale * 128;
        store_scale_preds[step_n_scale] = last_step_n_scale_offset < get<1>(residue_mnk);
        store_scale_masks[step_n_scale] =
            ((last_step_n_scale_offset + 64) < get<1>(residue_mnk)) ? 0xFFFFu : 0x00FFu;
      } else {
        store_scale_preds[step_n_scale] = true;
      }
    });

    // 4.2 walk the tensors with base + increment to keep the loop body free of address math
    auto smem_act_tensor_ptr_iter = smem_act_tensor_ptr_read_per_lane;
    auto gD_ptr_iter = gD_ptr_per_lane;
    int scale_row = warp_idx;
    __syncthreads();  // wait for activation tensor tsm store

    if constexpr (BlockM == 256 && BlockN == 256 && !IsNBoundary) {
      // Each group of eight lanes quantizes 32 contiguous activations. Keep
      // both packed pairs local so each lane can issue a single 16-bit store.
      constexpr int kValues = 4;
      constexpr int kLanes = 32 / kValues;
      const int group = lane_idx / kLanes;
      #pragma unroll 1
      for (int step_m = 0; step_m < num_iter_m; ++step_m) {
        const int row = warp_idx + step_m * WARP_NUM;
        const auto* src = smem_act_tensor_ptr + row * quant_layout_stride_warp_m + lane_idx * kValues;
        float values[kValues];
        uint32_t peak = 0;
        #pragma unroll
        for (int j = 0; j < kValues; ++j) {
          values[j] = src[j];
          const uint32_t bits = __float_as_uint(fabsf(values[j]));
          peak = peak > bits ? peak : bits;
        }
        #pragma unroll
        for (int delta = kLanes / 2; delta > 0; delta /= 2) {
          const uint32_t other = __shfl_xor_sync(0xffffffff, peak, delta);
          peak = peak > other ? peak : other;
        }
        const uint32_t exponent = deep_gemm::epilogue::quant::mxfp4_scale_bits(peak) & 0x7F800000u;
        const float inv = deep_gemm::epilogue::quant::mxfp4_inverse(exponent);
        if (lane_idx % kLanes == 0) {
          auto* scales = reinterpret_cast<uint8_t*>(&gSFD_ptr[row + (group / 2) * SFM]);
          scales[group % 2] = static_cast<uint8_t>(exponent >> 23);
        }
        const auto lo = deep_gemm::epilogue::quant::fp4_pair(values[1] * inv, values[0] * inv);
        const auto hi = deep_gemm::epilogue::quant::fp4_pair(values[3] * inv, values[2] * inv);
        auto* dst = gD_ptr + row * out_quant_layout_stride_warp_m;
        reinterpret_cast<uint16_t*>(dst)[lane_idx] = static_cast<uint16_t>(lo | (hi << 8));
      }
      return;
    }

    // keep the loop rolled: the body is big and the epilogue is instruction fetch bound,
    #pragma unroll 1
    for (int step_m = 0; step_m < num_iter_m; ++step_m) {
      // unroll manually inner loops to mitigate compte deps
      ElementAccumulator rC[WARP_ITER_NUM_N]; // float values for load
      uint32_t scale_bits_u32[WARP_ITER_NUM_N]; // vreg for calculating e8m0 scale.
      uint8_t val_2f4_packeds[WARP_ITER_NUM_N]; // packed f4 values
      VectorTypeOutputScale scale_e8m0s[SCALE_WARP_ITER_NUM_N];

      downcast_to_mxfp4<
        WARP_ITER_NUM_N,
        quant_layout_stride_warp_iter_n>(
          smem_act_tensor_ptr_iter,
          rC,
          scale_bits_u32,
          val_2f4_packeds,
          scale_e8m0s
        );

      // 5-0. dump sacles into gmem
      cute::for_each(make_int_sequence<SCALE_WARP_ITER_NUM_N>{}, [&](auto step_n_scale) {
        // scales are in sreg, all lane write into the same location will be collapsed.
        if (store_scale_preds[step_n_scale]) {
          if constexpr (!cute::is_same_v<ScaleLayout, void>) {
            ScaleLayout::store(gSFD_ptr + scale_row, SFM, parity, step_n_scale, scale_e8m0s[step_n_scale]);
          } else if constexpr (IsBlockN64) {
            // BlockN == 64 implies ShapeN % BlockN == 0, so this tile owns exactly one uint8
            // scale and the neighbour parity byte belongs to the neighbour N tile.
            uint8_t* dst_sfd = reinterpret_cast<uint8_t*>(&gSFD_ptr[scale_row + step_n_scale * SFM]);
            dst_sfd[parity] = *reinterpret_cast<uint8_t*>(&scale_e8m0s[step_n_scale]);
            if (pad_hi_byte) dst_sfd[1] = 0;
          } else if constexpr (IsNBoundary) {
            gSFD_ptr[scale_row + step_n_scale * SFM] =
                *reinterpret_cast<uint16_t*>(&scale_e8m0s[step_n_scale]) & store_scale_masks[step_n_scale];
          } else {
            gSFD_ptr[scale_row + step_n_scale * SFM] =
                *reinterpret_cast<uint16_t*>(&scale_e8m0s[step_n_scale]);
          }
        }
      });

      // 5. dump quanted values into gmem
      cute::for_each(make_int_sequence<WARP_ITER_NUM_N>{}, [&](auto step_n) {
        constexpr int out_offset_ = step_n * out_quant_layout_stride_warp_iter_n;
        if (store_val_preds[step_n]) {
          gD_ptr_iter[out_offset_] = val_2f4_packeds[step_n];
        }
      });

      smem_act_tensor_ptr_iter += quant_layout_stride_warp_iter_m;
      gD_ptr_iter += out_quant_layout_stride_warp_iter_m;
      scale_row += WARP_NUM;
    }
  }

  template<
    class ProblemShapeMNKL,
    class BlockShapeMNK,
    class BlockCoordMNKL,
    class FrgEngine, class FrgLayout,
    class TiledMma,
    class ResidueMNK
  >
  CUTLASS_DEVICE void
  operator()(
      ProblemShapeMNKL problem_shape_mnkl,
      BlockShapeMNK blk_shape_MNK,
      BlockCoordMNKL blk_coord_mnkl,
      cute::Tensor<FrgEngine, FrgLayout> const& accumulators,
      TiledMma tiled_mma,
      ResidueMNK residue_mnk,
      int thread_idx,
      char* smem_buf) {

    // the M boundary is handled by the quant loop trip count inside `apply`, so only the N
    // boundary needs a dedicated instantiation.
    if constexpr (kIsAlignedN) {
      apply<false>(problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl, accumulators, tiled_mma, residue_mnk, thread_idx, smem_buf);
    } else {
      const bool n_boundary = get<1>(residue_mnk) < get<1>(blk_shape_MNK);
      if (n_boundary) {
        apply<true>(problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl, accumulators, tiled_mma, residue_mnk, thread_idx, smem_buf);
      } else {
        apply<false>(problem_shape_mnkl, blk_shape_MNK, blk_coord_mnkl, accumulators, tiled_mma, residue_mnk, thread_idx, smem_buf);
      }
    }
  }
  
private:
  Params params;
  ThreadEpilogueOp epilogue_op;
};

/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace collective
} // namespace epilogue
} // namespace cutlass

/////////////////////////////////////////////////////////////////////////////////////////////////
