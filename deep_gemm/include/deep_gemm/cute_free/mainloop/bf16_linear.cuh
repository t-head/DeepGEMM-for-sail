#pragma once

#include <deep_gemm/impls/bf16_gemm_cute_free.cuh>


namespace deep_gemm {
namespace mainloop {

enum class CopyOrder { Default, PairedStrips, SplitWeight, PairedFragments, AlternatingFragments, PairedPanels };

template <typename Element,
          typename G2SAtomA, typename G2SAtomB,
          typename S2RAtomA, typename S2RAtomB,
          typename MmaAtom,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_M, int WARP_N, int WARP_K, int STAGES,
          bool DenseS2Opt, bool OverlapPrologue, class BlockSync = DefaultBlockSync,
          int MmaRows = 1>
struct LinearMainloop {
  static_assert(BLOCK_K == 64 && WARP_K == 64);
  using Base = Mainloop<Element, G2SAtomA, G2SAtomB, S2RAtomA, S2RAtomB, MmaAtom, BLOCK_M, BLOCK_N,
                        BLOCK_K, WARP_M, WARP_N, WARP_K, STAGES, DenseS2Opt, OverlapPrologue, BlockSync>;
  using Params = typename Base::Params;
  static constexpr auto kMmasPerWarpM = Base::kMmasPerWarpM;
  static constexpr auto kMmasPerWarpN = Base::kMmasPerWarpN;
  static constexpr auto kAccumPerThread = Base::kAccumPerThread;
  static_assert(Base::kKStepsPerWarp == 4);
  static constexpr auto kUseKPairUnroll = Base::kUseKPairUnroll;
  static __device__ __forceinline__ Element* a_slot(char* smem, int i) { return Base::a_slot(smem, i); }
  static __device__ __forceinline__ Element* b_slot(char* smem, int i) { return Base::b_slot(smem, i); }

  using BasesA = arch::TsmBase[kMmasPerWarpM];
  using BasesB = arch::TsmBase[kMmasPerWarpN];

  // A 64-wide transposed warp occupies one swizzle plane. Hoist its origin out of the fragment loop.
  template<class Atom, int Width, int Count>
  static __device__ __forceinline__ void bases(Element const* ptr, int warp, arch::TsmBase (&out)[Count]) {
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ != 100
    if constexpr (Atom::kTrans && Width == Atom::kSwzlW) {
      auto origin = arch::smem_ptr_to_tsm_base(ptr, warp * Atom::kSubTileStride16B);
      #pragma unroll
      for (int i = 0; i < Count; ++i) out[i] = origin + Atom::mn_offset(i * 16);
      return;
    }
#endif
    Base::template fragment_bases<Atom, 16>(ptr, {warp * Width, 0}, out);
  }

  static __device__ __forceinline__ void fragment_bases(
      char* smem, int stage, int row, int col, BasesA& a, BasesB& b) {
    bases<S2RAtomA, WARP_M>(a_slot(smem, stage), row, a);
    bases<S2RAtomB, WARP_N>(b_slot(smem, stage), col, b);
  }

  // Wide dX projections alternate A/B fragments to overlap transposed loads.
  template <int SrcKStep, CopyOrder Order = CopyOrder::Default>
  static __device__ __forceinline__ void issue_s2r_pair(
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      uint32_t (&a_dst)[kMmasPerWarpM][4],
      uint32_t (&b_dst)[kMmasPerWarpN][4]) {
    constexpr int groups = Order == CopyOrder::PairedFragments ? 2 :
                           Order == CopyOrder::AlternatingFragments ? 4 : 1;
    if constexpr (groups == 1)
      return Base::template issue_s2r_pair<SrcKStep>(tsm_add_base_a, tsm_add_base_b, a_dst, b_dst);
    static_assert(kMmasPerWarpM % groups == 0 && kMmasPerWarpN % groups == 0);
    constexpr int rows = kMmasPerWarpM / groups;
    constexpr int cols = kMmasPerWarpN / groups;
    #pragma unroll
    for (int g = 0; g < groups; ++g) {
      #pragma unroll
      for (int m = g * rows; m < (g + 1) * rows; ++m)
        S2RAtomA::load(tsm_add_base_a[m], SrcKStep, a_dst[m]);
      #pragma unroll
      for (int n = g * cols; n < (g + 1) * cols; ++n)
        S2RAtomB::load(tsm_add_base_b[n], SrcKStep, b_dst[n]);
    }
  }

  template <CopyOrder Order = CopyOrder::Default>
  static __device__ __forceinline__ void issue_g2s_and_wait(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next) {
    if constexpr (!DenseS2Opt || STAGES > 2)
      cutlass::arch::cp_async_wait<STAGES - 2>();
    BlockSync::join_input_stage();
    if (issue_g2s) {
      if (warp_id == 0) {
        if constexpr (Order == CopyOrder::PairedPanels) {
          #pragma unroll
          for (int half = 0; half < 2; ++half) {
            G2SAtomA::load_half(g2s_smem_a, params.ptr_A, params.M, params.lda, m_offset, k_offset_next, half);
            G2SAtomB::load_half(g2s_smem_b, params.ptr_B, params.N, params.ldb, n_offset, k_offset_next, half);
          }
        } else if constexpr (Order == CopyOrder::SplitWeight) {
          // Interleave the activation tile with the two halves of the weight tile.
          static_assert(BLOCK_M == 256 && BLOCK_N == 256 && BLOCK_K == 64);
          G2SAtomB::load_half(g2s_smem_b, params.ptr_B, params.N, params.ldb, n_offset, k_offset_next, 0);
          G2SAtomA::load(g2s_smem_a, params.ptr_A, params.M, params.lda, m_offset, k_offset_next);
          G2SAtomB::load_half(g2s_smem_b, params.ptr_B, params.N, params.ldb, n_offset, k_offset_next, 1);
        } else if constexpr (Order == CopyOrder::PairedStrips) {
          static_assert(BLOCK_M == 256 && BLOCK_N == 256 && BLOCK_K == 64);
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            G2SAtomA::load_strip(g2s_smem_a, params.ptr_A, params.M, params.lda, m_offset, k_offset_next, i);
            G2SAtomB::load_strip(g2s_smem_b, params.ptr_B, params.N, params.ldb, n_offset, k_offset_next, (i + 1) % 4);
          }
        } else {
          G2SAtomA::load(g2s_smem_a, params.ptr_A, params.M, params.lda, m_offset, k_offset_next);
          G2SAtomB::load(g2s_smem_b, params.ptr_B, params.N, params.ldb, n_offset, k_offset_next);
        }
      }
    }
    // Even drain iterations commit an empty group to advance the async FIFO.
    cutlass::arch::cp_async_fence();
    if constexpr (DenseS2Opt && STAGES == 2) {
      cutlass::arch::cp_async_wait<1>();
      BlockSync::join_input_stage();
    }
  }

  template <CopyOrder Order = CopyOrder::Default, int Step = 0>
  static __device__ __forceinline__ void prefetch_stage(
      char* smem, int stage, int row, int col,
      uint32_t (&a)[kMmasPerWarpM][4], uint32_t (&b)[kMmasPerWarpN][4]) {
    BasesA ba;
    BasesB bb;
    fragment_bases(smem, stage, row, col, ba, bb);
    constexpr auto order = Order == CopyOrder::AlternatingFragments ? Order : CopyOrder::Default;
    issue_s2r_pair<Step, order>(ba, bb, a, b);
  }

  template <int Begin, int End>
  static __device__ __forceinline__ void mma_range(
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      uint32_t (&a)[kMmasPerWarpM][4],
      uint32_t (&b)[kMmasPerWarpN][4]) {
    // Reuse each B fragment across MmaRows rows without changing the K order.
    static_assert(MmaRows > 0 && kMmasPerWarpM % MmaRows == 0);
    #pragma unroll
    for (int t = Begin; t < End; ++t) {
      const int m = t / (MmaRows * kMmasPerWarpN) * MmaRows + t % MmaRows;
      const int n = t / MmaRows % kMmasPerWarpN;
      MmaAtom::mma(accum[m][n], a[m], b[n], accum[m][n]);
    }
  }

  template <bool Interleave = false, CopyOrder Order = CopyOrder::Default>
  static __device__ __forceinline__ void mma_tile(
      int stage, int warp_row, int warp_col, int warp_k,
      char* smem,
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      // G2S pipeline parameters
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      bool skip_preload,
      int next_stage,
      uint32_t (&a_reg)[2][kMmasPerWarpM][4],
      uint32_t (&b_reg)[2][kMmasPerWarpN][4],
      bool first_done = false, bool defer_last = false) {

    BasesA a;
    BasesB b;
    fragment_bases(smem, stage, warp_row, warp_col, a, b);
    if (!skip_preload)
      Base::template issue_s2r_pair<0>(a, b, a_reg[0], b_reg[0]);

    // Four K steps. The persistent pipeline can consume the first or last MMA in the epilogue.
    constexpr int count = kMmasPerWarpM * kMmasPerWarpN;
    issue_s2r_pair<1, Order>(a, b, a_reg[1], b_reg[1]);
    if (!first_done) mma_range<0, count>(accum, a_reg[0], b_reg[0]);
    issue_s2r_pair<2, Order>(a, b, a_reg[0], b_reg[0]);
    mma_range<0, count>(accum, a_reg[1], b_reg[1]);
    issue_s2r_pair<3, Order>(a, b, a_reg[1], b_reg[1]);
    const bool fold = Order == CopyOrder::SplitWeight && defer_last;
    if (!fold) mma_range<0, count>(accum, a_reg[0], b_reg[0]);
    issue_g2s_and_wait<Order>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                              params, m_offset, n_offset, k_offset_next);
    if (fold) return;
    constexpr int lead = Interleave ? 4 : 0;
    static_assert(lead <= count);
    if (!defer_last) mma_range<0, lead>(accum, a_reg[1], b_reg[1]);
    prefetch_stage<Order>(smem, next_stage, warp_row, warp_col, a_reg[0], b_reg[0]);
    if (!defer_last) mma_range<lead, count>(accum, a_reg[1], b_reg[1]);
  }

  template <bool FullGroups = false, bool Interleave = false, CopyOrder Order = CopyOrder::Default>
  static __device__ __forceinline__ void run(
      Params const& params,
      char* smem,
      int warp_id, int warp_row, int warp_col, int warp_k,
      int m_offset, int n_offset,
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread]) {
    if constexpr (!FullGroups && MmaRows == 1 && !S2RAtomA::kTrans && !S2RAtomB::kTrans)
      return Base::run(params, smem, warp_id, warp_row, warp_col, warp_k, m_offset, n_offset, accum);
    const int total_k_tiles = math::ceil_div(params.K, BLOCK_K);
    int k_tile_to_load = OverlapPrologue ? 1 : 0;
    #pragma unroll
    for (int s = k_tile_to_load; s < STAGES && k_tile_to_load < total_k_tiles; ++s) {
      if (warp_id == 0) {
        G2SAtomA::load(a_slot(smem, s), params.ptr_A, params.M, params.lda, m_offset, k_tile_to_load * BLOCK_K);
        G2SAtomB::load(b_slot(smem, s), params.ptr_B, params.N, params.ldb, n_offset, k_tile_to_load * BLOCK_K);
      }
      cutlass::arch::cp_async_fence();
      ++k_tile_to_load;
    }
    if (k_tile_to_load >= STAGES) {
      cutlass::arch::cp_async_wait<STAGES - 1>();
    } else {
      cutlass::arch::cp_async_wait<0>();
    }
    BlockSync::sync();

    int read_stage = 0;

    uint32_t a_reg[2][kMmasPerWarpM][4];
    uint32_t b_reg[2][kMmasPerWarpN][4];

    if constexpr (FullGroups) {
      // These projections have an integral number of four-stage groups.
      static_assert(STAGES == 4 && !OverlapPrologue);
      auto group = [&](int base, bool issue) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s)
          mma_tile<Interleave, Order>(s, warp_row, warp_col, warp_k, smem, accum,
              warp_id, issue, a_slot(smem, s), b_slot(smem, s), params, m_offset, n_offset,
              (base + s + STAGES) * BLOCK_K, base + s != 0, (s + 1) % STAGES, a_reg, b_reg);
      };
      group(0, true);
      #pragma unroll 1
      for (int t = STAGES; t < total_k_tiles - STAGES; t += STAGES) group(t, true);
      group(total_k_tiles - STAGES, false);
    } else {
      for (int k_iter = 0; k_iter < total_k_tiles; ++k_iter) {
        bool issue_g2s = (k_tile_to_load < total_k_tiles);
        int next_read_stage = (read_stage + 1 >= STAGES) ? 0 : read_stage + 1;

        mma_tile(read_stage, warp_row, warp_col, warp_k, smem, accum,
                 warp_id, issue_g2s,
                 a_slot(smem, read_stage), b_slot(smem, read_stage),
                 params, m_offset, n_offset, k_tile_to_load * BLOCK_K,
                 /*skip_preload=*/ (k_iter > 0),
                 /*next_stage=*/ next_read_stage,
                 a_reg, b_reg);

        if (issue_g2s) ++k_tile_to_load;
        if (++read_stage >= STAGES) read_stage = 0;
      }
    }

    cutlass::arch::cp_async_wait<0>();
    BlockSync::sync();
  }

};

} // namespace mainloop

template <typename Element, int CubeH, int CubeW, int Policy = 1, bool MNMajor = false, int Group = 1>
struct LinearLoad : copy::AiuG2SAtom<Element, CubeH, CubeW, Policy> {
  static __device__ __forceinline__ void load_half(
      Element* smem_dst, Element const* gmem_base, int rows, int ld,
      int row_offset, int col_offset, int half) {
    static_assert(!MNMajor && CubeH % 32 == 0 && CubeW == 64);
    constexpr int height = CubeH / 2;
    arch::aiu_bulk_tensor_load_bf16<height, CubeW, Policy>(
        smem_dst + half * height * CubeW, gmem_base, rows, ld,
        row_offset + half * height, col_offset);
  }

  static __device__ __forceinline__ void load_strip(
      Element* smem_dst, Element const* gmem_base, int rows, int ld,
      int row_offset, int col_offset, int j) {
    static_assert(MNMajor && CubeW == 64 && CubeH % 64 == 0);
    arch::aiu_bulk_tensor_load_bf16<CubeW, 64, Policy>(
        smem_dst + j * CubeW * 64, gmem_base, ld, rows,
        col_offset, row_offset + j * 64);
  }

  static __device__ __forceinline__ void load(
      Element* smem_dst, Element const* gmem_base,
      int rows, int ld, int row_offset, int col_offset) {
    static_assert(cutlass::platform::is_same<Element, cutlass::bfloat16_t>::value,
                  "AiuG2SAtom: only bf16 is supported by the arch layer today");
    if constexpr (MNMajor) {
      // Physical [K, M/N] tiles are strips of 64 contiguous columns.
      static_assert(CubeW == 64 && CubeH % 64 == 0);
#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ != 100
      if constexpr (Group > 1) {
        static_assert(CubeH % (64 * Group) == 0);
        #pragma unroll
        for (int j = 0; j < CubeH / 64; j += Group) {
          arch::aiu_bulk_tensor_load_bf16<64, 64, Policy, Group, CubeH / 64>(
              smem_dst + j * CubeW * 64, gmem_base + row_offset, ld, rows, col_offset, 0, j);
        }
        return;
      }
#endif
      #pragma unroll
      for (int j = 0; j < CubeH / 64; ++j) {
        load_strip(smem_dst, gmem_base, rows, ld, row_offset, col_offset, j);
      }
      return;
    }
    copy::AiuG2SAtom<Element, CubeH, CubeW, Policy>::load(
        smem_dst, gmem_base, rows, ld, row_offset, col_offset);
  }
};

template <int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_M, int WARP_N, int WARP_K, int STAGES,
          bool DenseS2Opt,
          bool OverlapPrologue,
          bool IsAlignedN,
          bool UsePackedStore,
          typename GemmTypeTag, typename ElementOutput = cutlass::bfloat16_t,
          int BCachePolicy = 1, bool NonPersistent = false, bool WithC = false,
          bool PrefetchCInPrologue = false, bool AMNMajor = false, bool BMNMajor = false,
          int GroupM = 2, int MmaRows = 1, int MNGroup = 1>
struct LinearTile : BF16GemmCuteFreeKernel<BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, WARP_K, STAGES,
        DenseS2Opt, OverlapPrologue, IsAlignedN, UsePackedStore, GemmTypeTag, ElementOutput> {
    using T = cutlass::bfloat16_t;
    using Epilogue = epilogue::Epilogue<ElementOutput, mma::Bf16MmaAtom::CLayout,
        WARP_M, WARP_N, IsAlignedN, UsePackedStore, /*Linear=*/true>;
    using G2SAtomA = LinearLoad<T, BLOCK_M, BLOCK_K, 1, AMNMajor, MNGroup>;
    using G2SAtomB = LinearLoad<T, BLOCK_N, BLOCK_K, BCachePolicy, BMNMajor, MNGroup>;
    using S2RAtomA = copy::TsmS2RAtom<T, BLOCK_M, BLOCK_K, false, AMNMajor>;
    using S2RAtomB = copy::TsmS2RAtom<T, BLOCK_N, BLOCK_K, true, BMNMajor>;
    using Mainloop = mainloop::LinearMainloop<T, G2SAtomA, G2SAtomB, S2RAtomA, S2RAtomB, mma::Bf16MmaAtom,
        BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, WARP_K, STAGES, DenseS2Opt, OverlapPrologue,
        mainloop::DefaultBlockSync, MmaRows>;
};

} // namespace deep_gemm
