#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cstdint>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/math.cuh>

#include <cute/ppu_tensor_mix.hpp>
#include <cutlass/gemm/config/gemm_operands.hpp>

#include <cute/atom/mma_traits_ppu0015.hpp>
#include <cute/atom/copy_traits_ppu0015_aiu.hpp>
#include <cute/algorithm/ppu_copy.hpp>

#include <deep_gemm/scheduler/fused_scheduler.cuh>
#include <deep_gemm/impls/ppu0010_fused_gemm_util.cuh>
#include <deep_gemm/common/utils_cutlass3.cuh>

using namespace cute;

namespace deep_gemm {

// PPU0015 fast path for single-CTA/CU warp-engine-saturated large tiles (kNumStages >= 3,
// SHAPE_K / BLOCK_K >= kNumStages):
//   - Branchless free-write-slot K-loop with zero-fence named barriers (__ppu_barrier_sync(0, BLOCK_SIZE, 0))
//   - Peeled first K-iteration for v.mm on zeroed accum
//   - Per-channel scales staged into retired K-stage TSM during tail drain
//   - Next-tile G2S prologue overlapped directly behind current-tile register-only packed bf16x2 epilogue
template <class _SrcT, GemmType kGemmType,
          uint32_t SHAPE_N, uint32_t SHAPE_K, uint32_t kNumGroups,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t WARP_M, uint32_t WARP_N,
          uint32_t BLOCK_SIZE, int kNumStages, bool kAlignedC = true>
__device__ __forceinline__ void
a8w8_perchannel_fused_moe_ppu15_fast_impl(const QuantGemmArgs args) {
    static_assert(kNumStages >= 3 && (SHAPE_K % BLOCK_K == 0) && (SHAPE_K / BLOCK_K) >= kNumStages,
                  "a8w8_perchannel_fused_moe_ppu15_fast_impl requires kNumStages >= 3, "
                  "SHAPE_K % BLOCK_K == 0, and SHAPE_K / BLOCK_K >= kNumStages.");

    constexpr uint32_t STRIDE_AM = SHAPE_K;
    constexpr int64_t STRIDE_BE = static_cast<int64_t>(SHAPE_N) * static_cast<int64_t>(SHAPE_K);
    constexpr int64_t STRIDE_CM = static_cast<int64_t>(SHAPE_N);
    constexpr int64_t STRIDE_BSE = static_cast<int64_t>(SHAPE_N);

    using SrcT = typename ToCutlassType<_SrcT>::type;
    using DstT = cutlass::bfloat16_t;
    using AccT = cute::conditional_t<cute::is_same_v<SrcT, int8_t>, int32_t, float>;
    using ElementScale = float;
    using TileShape = cute::Shape<cute::Int<BLOCK_M>, cute::Int<BLOCK_N>, cute::Int<BLOCK_K>>;
    using ArchTag = cutlass::arch::PPU0015;

    using MmaInst = typename cutlass::gemm::config::GetMmaInst<ArchTag, SrcT, SrcT, AccT>::type;
    using TiledMma = cute::TiledMMA<
      cute::MMA_Atom<MmaInst>,
      cute::Layout<Shape<Int<BLOCK_M / WARP_M>, Int<BLOCK_N / WARP_N>, _1>>>;

    using TileScheduler = FusedGemmScheduler<kGemmType, SHAPE_N, SHAPE_K, BLOCK_M, BLOCK_N, kNumGroups,
                                             math::ceil_div(SHAPE_N, BLOCK_N), 8>;

    constexpr uint32_t kSmemASize = smem_a_size(sizeof(SrcT), kNumStages, BLOCK_M, BLOCK_K);
    extern __shared__ __align__(128) uint8_t smem_buffer[];
    SrcT* smem_a = reinterpret_cast<SrcT*>(smem_buffer);
    SrcT* smem_b = reinterpret_cast<SrcT*>(smem_buffer + kSmemASize);

    uint32_t thread_idx = threadIdx.x;
    int warp_idx = cutlass::canonical_warp_idx_sync();
    uint32_t shape_m = args.shape_m;

    static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<SrcT>::value;
    using ACopyInst = cute::PPU_CP_ASYNC_CACHEALWAYS_ZFILL<cutlass::uint128_t>;
    using GemmOperandA = cutlass::gemm::config::Gemm_Hybrid_Operand<
            ArchTag, SrcT, false, AlignmentA, cute::Int<BLOCK_K>, BLOCK_SIZE,
            ACopyInst, cute::Int<BLOCK_M>>;
    using TilerA = typename GemmOperandA::GmemTiledCopy::Tiler_MN;
    using ACopyConfig = CopyAToTsmConfig<SrcT, TilerA, BLOCK_M, BLOCK_K, BLOCK_SIZE>;
    static_assert(BLOCK_M <= ACopyConfig::TILER_M || (BLOCK_M % ACopyConfig::TILER_M == 0),
                  "prefetch_A_token_offsets requires complete M-copy tiling (BLOCK_M <= TILER_M or BLOCK_M % TILER_M == 0).");
    using SmemLayoutA = decltype(tile_to_shape(typename GemmOperandA::SmemLayoutAtom{},
            Shape<cute::Int<BLOCK_M>, cute::Int<BLOCK_K>, cute::Int<kNumStages>>{}));

    typename GemmOperandA::GmemTiledCopy gmem_tiled_copy_A;
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    Tensor sA = cute::make_tensor(cute::make_smem_ptr(smem_a), SmemLayoutA{});
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);

    using GemmOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
            ArchTag, SrcT, false, cute::Int<BLOCK_N>, cute::Int<BLOCK_K>, true>;
    using SmemLayoutB = decltype(tile_to_shape(typename GemmOperandB::SmemLayoutAtom{},
            Shape<cute::Int<BLOCK_N>, cute::Int<BLOCK_K>, cute::Int<kNumStages>>{}));

    typename GemmOperandB::GmemTiledCopy gmem_tiled_copy_B;
    using TilerB = typename GemmOperandB::GmemTiledCopy::Tiler_MN;
    auto shape_B = cute::make_shape(Int<SHAPE_N>{}, Int<SHAPE_K>{});
    auto stride_B = cute::make_shape((int)SHAPE_K, _1{});
    gmem_tiled_copy_B.desc_.template init<SrcT, false, get<0>(TilerB{}), get<1>(TilerB{})>(nullptr, SHAPE_N, SHAPE_K, stride_B);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);
    Tensor sB = cute::make_tensor(cute::make_smem_ptr(smem_b), SmemLayoutB{});
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);

    using ScaleCopyInst = cute::PPU_CP_ASYNC_CACHEALWAYS_ZFILL<ElementScale>;
    auto copy_scaleA_to_tsm = [&](ElementScale* smem_scale_a, const int* blk_token_base) {
      CUTLASS_PRAGMA_UNROLL
      for (uint32_t tid = thread_idx; tid < BLOCK_M; tid += BLOCK_SIZE) {
        uint32_t token_offset = __ldg(blk_token_base + tid);
        bool token_mask = token_offset < shape_m;
        const ElementScale* src_ptr = reinterpret_cast<const ElementScale*>(args.scale_a_ptr) + token_offset;
        ScaleCopyInst::copy(*src_ptr, *(smem_scale_a + tid), token_mask);
      }
    };
    auto copy_scaleB_to_tsm = [&](ElementScale* smem_scale_b, const ElementScale* gmem_scale_b, uint32_t blk_n_offset) {
      CUTLASS_PRAGMA_UNROLL
      for (uint32_t tid = thread_idx; tid < BLOCK_N; tid += BLOCK_SIZE) {
        bool mask = blk_n_offset + tid < SHAPE_N;
        ScaleCopyInst::copy(*(gmem_scale_b + tid), *(smem_scale_b + tid), mask);
      }
    };

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));
    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));

    using SmemCopyAtomA = typename GemmOperandA::SmemCopyAtom;
    using SmemCopyAtomB = typename GemmOperandB::SmemCopyAtom;

    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
    Tensor tCsA            = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));
    Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA);

    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
    Tensor tCsB            = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));
    Tensor tCrB_copy_view  = smem_thr_copy_B.retile_D(tCrB);

    auto blk_mn_shape = Shape<Int<BLOCK_M>, Int<BLOCK_N>>{};
    Tensor cC = make_identity_tensor(blk_mn_shape);
    Tensor tCcC = thr_mma.partition_C(cC);

    uint32_t m_block_idx, n_block_idx;
    TileScheduler deep_scheduler(args.aligned_num_m_blocks, args.expert_ids_and_cumsum);

    constexpr int kTotalKTiles = SHAPE_K / BLOCK_K;
    constexpr int kPrologueStages = kNumStages - 1;
    constexpr int K_BLOCK_MAX = CUTE_STATIC_V(size<2>(tCrA_copy_view));
    constexpr int K_ATOM_PER_COPY = CUTE_STATIC_V(size<2>(tCrA)) / K_BLOCK_MAX;

    auto cta_sync_k = [&]() {
      __ppu_wait_tsmcnt(0);
      __ppu_barrier_sync(0, BLOCK_SIZE, 0);
    };

    uint32_t token_offsets[ACopyConfig::M_ITER];
    uint32_t cur_group_idx = 0;
    uint32_t cur_cumsum_m_block = 0;
    uint32_t cur_n_block_idx = 0;
    uint32_t cur_valid_m = 0;
    uint32_t cur_c_row_base = 0;

    auto issue_prologue = [&](uint32_t n_blk, int& k_tile_iter, int& k_tile_count) {
      cur_group_idx = deep_scheduler.curr_group_idx;
      cur_cumsum_m_block = deep_scheduler.cumsum_m_block_idx;
      cur_n_block_idx = n_blk;
      cur_valid_m = deep_scheduler.valid_m_in_block;
      cur_c_row_base = deep_scheduler.curr_block_m_offset;

      const int* blk_token_base =
          args.sorted_token_ids + static_cast<int64_t>(cur_cumsum_m_block) * static_cast<int64_t>(BLOCK_M);
      prefetch_A_token_offsets<SrcT, TilerA, BLOCK_M, BLOCK_K, BLOCK_SIZE>(
          token_offsets, blk_token_base, shape_m, thread_idx);

      const SrcT* gmem_b = static_cast<const SrcT*>(args.b_ptr) + static_cast<int64_t>(cur_group_idx) * STRIDE_BE;
      auto blk_coord_mnkl = make_coord(uint32_t(0), cur_n_block_idx, _, _1{});
      Tensor mB_nk = cute::make_tensor(cute::make_gmem_ptr(gmem_b), shape_B, stride_B);
      Tensor gB = cute::local_tile(cute::make_mix_tensor_like(mB_nk), TileShape{}, take<0,3>(blk_coord_mnkl), Step< X,_1,_1>{});
      Tensor tBgB = gmem_thr_copy_B.partition_S(gB);

      k_tile_iter = 0;
      k_tile_count = kTotalKTiles;
      CUTLASS_PRAGMA_UNROLL
      for (int k_pipe = 0; k_pipe < kPrologueStages; ++k_pipe) {
        copy_A_to_tsm<SrcT, ACopyInst, TilerA, BLOCK_M, BLOCK_K, STRIDE_AM>(
            tAsA(_,_,_,k_pipe), args.a_ptr,
            token_offsets, BLOCK_K * k_tile_iter, shape_m, thread_idx, cute::Int<BLOCK_SIZE>{});
        copy_aiu(gmem_tiled_copy_B, tBgB(_,_,_,k_tile_iter), tBsB(_,_,_,k_pipe), warp_idx);
        ++k_tile_iter;
        cp_async_fence();
        --k_tile_count;
      }
    };

    bool has_work = deep_scheduler.fetch_next_work(m_block_idx, n_block_idx);
    if (!has_work) {
        return;
    }

    int k_tile_iter = 0;
    int k_tile_count = 0;
    issue_prologue(n_block_idx, k_tile_iter, k_tile_count);

    #pragma clang loop licm(disable)
    while (has_work) {
      const uint32_t blk_n_offset = cur_n_block_idx * BLOCK_N;
      const int* blk_token_base =
          args.sorted_token_ids + static_cast<int64_t>(cur_cumsum_m_block) * static_cast<int64_t>(BLOCK_M);
      const SrcT* gmem_b = static_cast<const SrcT*>(args.b_ptr) + static_cast<int64_t>(cur_group_idx) * STRIDE_BE;
      auto blk_coord_mnkl = make_coord(uint32_t(0), cur_n_block_idx, _, _1{});
      Tensor mB_nk = cute::make_tensor(cute::make_gmem_ptr(gmem_b), shape_B, stride_B);
      Tensor gB = cute::local_tile(cute::make_mix_tensor_like(mB_nk), TileShape{}, take<0,3>(blk_coord_mnkl), Step< X,_1,_1>{});
      Tensor tBgB = gmem_thr_copy_B.partition_S(gB);
      const ElementScale* gmem_scale_b = reinterpret_cast<const ElementScale*>(args.scale_b_ptr)
          + static_cast<int64_t>(cur_group_idx) * STRIDE_BSE + static_cast<int64_t>(blk_n_offset);

      clear(accum);

      int smem_pipe_read  = 0;
      int smem_pipe_write = kNumStages - 1;

      Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
      Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);

      if constexpr (K_BLOCK_MAX > 1) {
        cp_async_wait<kPrologueStages - 1>();
        cta_sync_k();

        copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
        copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
      }

      auto run_hot_tile = [&]() {
        for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
          constexpr int kb = decltype(k_block)::value;
          if constexpr (kb == 0) {
            copy_A_to_tsm<SrcT, ACopyInst, TilerA, BLOCK_M, BLOCK_K, STRIDE_AM>(
                tAsA(_,_,_,smem_pipe_write), args.a_ptr,
                token_offsets, BLOCK_K * k_tile_iter, shape_m, thread_idx, cute::Int<BLOCK_SIZE>{});
            copy_aiu(gmem_tiled_copy_B, tBgB(_,_,_,k_tile_iter), tBsB(_,_,_,smem_pipe_write), warp_idx);
            cp_async_fence();
            ++k_tile_iter;
            ++smem_pipe_write;
            smem_pipe_write = (smem_pipe_write == kNumStages) ? 0 : smem_pipe_write;
          }
          if constexpr (kb == K_BLOCK_MAX - 1) {
            cp_async_wait<kNumStages - 2>();
            cta_sync_k();
            ++smem_pipe_read;
            smem_pipe_read = (smem_pipe_read == kNumStages) ? 0 : smem_pipe_read;
            tCsA_p = tCsA(_,_,_,smem_pipe_read);
            tCsB_p = tCsB(_,_,_,smem_pipe_read);
          }
          constexpr int kb_next = (kb + 1) % K_BLOCK_MAX;
          copy(smem_tiled_copy_A, tCsA_p(_,_,Int<kb_next>{}), tCrA_copy_view(_,_,Int<kb_next>{}));
          copy(smem_tiled_copy_B, tCsB_p(_,_,Int<kb_next>{}), tCrB_copy_view(_,_,Int<kb_next>{}));

          CUTLASS_PRAGMA_UNROLL
          for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
            auto atom_idx = kb * K_ATOM_PER_COPY + k_loop;
            cute::gemm(tiled_mma, accum, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), accum);
          }
        });
      };

      run_hot_tile();
      --k_tile_count;

      CUTLASS_PRAGMA_NO_UNROLL
      while (k_tile_count > 0) {
        run_hot_tile();
        --k_tile_count;
      }

      ElementScale* smem_scale_a = reinterpret_cast<ElementScale*>(sA(_,_,smem_pipe_write).data().get());
      ElementScale* smem_scale_b = reinterpret_cast<ElementScale*>(sB(_,_,smem_pipe_write).data().get());
      for_each(make_int_sequence<kPrologueStages>{}, [&](auto tail_idx) {
        constexpr int t = decltype(tail_idx)::value;
        for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
          constexpr int kb = decltype(k_block)::value;
          if constexpr (t == 0 && kb == 0) {
            copy_scaleA_to_tsm(smem_scale_a, blk_token_base);
            copy_scaleB_to_tsm(smem_scale_b, gmem_scale_b, blk_n_offset);
            cp_async_fence();
          }
          if constexpr (kb < K_BLOCK_MAX - 1) {
            copy(smem_tiled_copy_A, tCsA_p(_,_,Int<kb + 1>{}), tCrA_copy_view(_,_,Int<kb + 1>{}));
            copy(smem_tiled_copy_B, tCsB_p(_,_,Int<kb + 1>{}), tCrB_copy_view(_,_,Int<kb + 1>{}));
          } else if constexpr (t + 1 < kPrologueStages) {
            constexpr int kRemInFlight = kPrologueStages - 1 - t;
            cp_async_wait<kRemInFlight>();
            cta_sync_k();
            ++smem_pipe_read;
            smem_pipe_read = (smem_pipe_read == kNumStages) ? 0 : smem_pipe_read;
            tCsA_p = tCsA(_,_,_,smem_pipe_read);
            tCsB_p = tCsB(_,_,_,smem_pipe_read);
            copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
            copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
          }
          CUTLASS_PRAGMA_UNROLL
          for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
            auto atom_idx = kb * K_ATOM_PER_COPY + k_loop;
            cute::gemm(tiled_mma, accum, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), accum);
          }
        });
      });
      cp_async_wait<0>();
      cta_sync_k();

      constexpr int kWarpM = decltype(size<1>(tCcC))::value;
      constexpr int kWarpN = decltype(size<2>(tCcC))::value;
      constexpr int kMmaM  = decltype(size<0,1>(tCcC))::value;
      constexpr int kMmaN  = decltype(size<0,2>(tCcC))::value;

      float sa_reg[kWarpM][kMmaM];
      CUTLASS_PRAGMA_UNROLL
      for (int wm = 0; wm < kWarpM; ++wm) {
        CUTLASS_PRAGMA_UNROLL
        for (int mm = 0; mm < kMmaM; ++mm) {
          const uint32_t local_row = get<0>(tCcC(make_coord(_0{}, mm, _0{}), wm, _0{}));
          sa_reg[wm][mm] = smem_scale_a[local_row];
        }
      }

      float2 sb_reg[kWarpN][kMmaN];
      CUTLASS_PRAGMA_UNROLL
      for (int wn = 0; wn < kWarpN; ++wn) {
        CUTLASS_PRAGMA_UNROLL
        for (int mn = 0; mn < kMmaN; ++mn) {
          const uint32_t n_idx = get<1>(tCcC(make_coord(_0{}, _0{}, mn), _0{}, wn));
          sb_reg[wn][mn] = *reinterpret_cast<const float2*>(smem_scale_b + n_idx);
        }
      }
      const uint32_t valid_m = cur_valid_m;
      const uint32_t c_row_base = cur_c_row_base;
      const uint32_t epi_blk_n_offset = blk_n_offset;
      cta_sync_k();

      // Overlap NEXT tile's G2S prologue behind CURRENT tile's register-only epilogue.
      has_work = deep_scheduler.fetch_next_work(m_block_idx, n_block_idx);
      if (has_work) {
        issue_prologue(n_block_idx, k_tile_iter, k_tile_count);
      }

      auto emit_epilogue = [&](auto full_m) {
        constexpr bool kFullM = decltype(full_m)::value;
        CUTLASS_PRAGMA_UNROLL
        for (int wm = 0; wm < kWarpM; ++wm) {
          CUTLASS_PRAGMA_UNROLL
          for (int mm = 0; mm < kMmaM; ++mm) {
            const uint32_t local_row = get<0>(tCcC(make_coord(_0{}, mm, _0{}), wm, _0{}));
            if (kFullM || local_row < valid_m) {
              const float sa = sa_reg[wm][mm];
              DstT* cur_c_ptr = reinterpret_cast<DstT*>(args.c_ptr)
                  + static_cast<int64_t>(c_row_base + local_row) * STRIDE_CM + static_cast<int64_t>(epi_blk_n_offset);
              CUTLASS_PRAGMA_UNROLL
              for (int wn = 0; wn < kWarpN; ++wn) {
                CUTLASS_PRAGMA_UNROLL
                for (int mn = 0; mn < kMmaN; ++mn) {
                  const uint32_t n_idx = get<1>(tCcC(make_coord(_0{}, mm, mn), wm, wn));
                  if constexpr (SHAPE_N % BLOCK_N == 0 && SHAPE_N % 2 == 0) {
                    const float a0 = static_cast<float>(accum(make_coord(_0{}, mm, mn), wm, wn));
                    const float a1 = static_cast<float>(accum(make_coord(_1{}, mm, mn), wm, wn));
                    const uint32_t pk =
                        tix::cvt_rte_bf16x2_f32((a1 * sa) * sb_reg[wn][mn].y, (a0 * sa) * sb_reg[wn][mn].x);
                    if constexpr (kAlignedC) {
                      *reinterpret_cast<uint32_t*>(cur_c_ptr + n_idx) = pk;
                    } else {
                      *reinterpret_cast<uint16_t*>(cur_c_ptr + n_idx) = static_cast<uint16_t>(pk & 0xffffu);
                      *reinterpret_cast<uint16_t*>(cur_c_ptr + n_idx + 1u) = static_cast<uint16_t>(pk >> 16);
                    }
                  } else if constexpr (SHAPE_N % 2 == 0) {
                    if (epi_blk_n_offset + n_idx < SHAPE_N) {
                      const float a0 = static_cast<float>(accum(make_coord(_0{}, mm, mn), wm, wn));
                      const float a1 = static_cast<float>(accum(make_coord(_1{}, mm, mn), wm, wn));
                      const uint32_t pk =
                          tix::cvt_rte_bf16x2_f32((a1 * sa) * sb_reg[wn][mn].y, (a0 * sa) * sb_reg[wn][mn].x);
                      if constexpr (kAlignedC) {
                        *reinterpret_cast<uint32_t*>(cur_c_ptr + n_idx) = pk;
                      } else {
                        *reinterpret_cast<uint16_t*>(cur_c_ptr + n_idx) = static_cast<uint16_t>(pk & 0xffffu);
                        *reinterpret_cast<uint16_t*>(cur_c_ptr + n_idx + 1u) = static_cast<uint16_t>(pk >> 16);
                      }
                    }
                  } else {
                    const float a0 = static_cast<float>(accum(make_coord(_0{}, mm, mn), wm, wn));
                    const float a1 = static_cast<float>(accum(make_coord(_1{}, mm, mn), wm, wn));
                    if (epi_blk_n_offset + n_idx < SHAPE_N) {
                      cur_c_ptr[n_idx] = DstT((a0 * sa) * sb_reg[wn][mn].x);
                    }
                    if (epi_blk_n_offset + n_idx + 1u < SHAPE_N) {
                      cur_c_ptr[n_idx + 1u] = DstT((a1 * sa) * sb_reg[wn][mn].y);
                    }
                  }
                }
              }
            }
          }
        }
      };
      if (valid_m >= BLOCK_M) {
        emit_epilogue(cute::true_type{});
      } else {
        emit_epilogue(cute::false_type{});
      }
    }
}

} // namespace deep_gemm

#pragma clang diagnostic pop
