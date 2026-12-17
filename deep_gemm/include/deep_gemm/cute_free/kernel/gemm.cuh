#pragma once

#include <cstdint>
#include <type_traits>

#include <cutlass/cutlass.h>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/memory_ppu.h>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/cute_free/mainloop/mainloop.cuh>
#include <deep_gemm/cute_free/epilogue/shared_c_tile.cuh>
#include <deep_gemm/cute_free/epilogue/warp_k_reduce.cuh>
#include <deep_gemm/cute_free/kernel/dense_gemm_params.cuh>
#include <deep_gemm/common/utils_cutlass3.cuh>

namespace deep_gemm {
namespace kernel {

// =============================================================================
// GemmKernel: data-type/platform-generic GEMM orchestrator.
//
// This is the "kernel" layer in the cutlass3-style stacking: it owns the
// top-level orchestration (scheduler -> mainloop -> epilogue) but is agnostic
// to the concrete copy / mma / epilogue implementations. The K-dimension
// pipeline lives in mainloop::Mainloop and the accumulator store in
// epilogue::Epilogue; those, together with the copy / mma atoms, are
// injected as template parameters (the "atom" layer), so a new data type or
// platform only needs a new set of atoms + a thin instance alias (see
// impls/bf16_gemm_cute_free.cuh).
//
// Template parameters:
//   Element_    : matrix element type (e.g. cutlass::bfloat16_t)
//   G2SAtomA/B_ : global->shared copy atoms for A / B (forwarded to Mainloop)
//   S2RAtomA/B_ : shared->register copy atoms for A / B (forwarded to Mainloop)
//   MmaAtom_    : warp-level MMA atom (exposes kMmaM/kMmaN/kMmaK/kAccumPerThread)
//   Epilogue_   : accumulator->global store (epilogue::Epilogue<...>)
//   BLOCK_M/N/K : CTA tile shape
//   WARP_M/N    : warp tile shape
//   STAGES      : number of pipeline stages (>= 2)
//   DenseS2Opt  : host-selected pipeline-overlap opt, forwarded to the Mainloop's
//                 wait schedule. Mirrors the cutlass3 DispatchPolicy's third
//                 parameter (MainloopPPUAiuOpt<Stages, Schedule, DenseS2Opt>) so
//                 both paths react to the same host decision.
//   GemmTypeTag : std::integral_constant<GemmType, ...>
//
// NOTE: SHAPE_N / SHAPE_K / NUM_GROUPS are deliberately NOT template parameters.
// The DenseGemm path passes the problem shape at RUNTIME (params.scheduler holds
// shape_m/shape_n/shape_k), matching DenseGemmScheduler. The mainloop and epilogue
// already took M/N/K from Params, so only the scheduler needed the change.
// =============================================================================

template <typename Element_,
          typename G2SAtomA_, typename G2SAtomB_,
          typename S2RAtomA_, typename S2RAtomB_,
          typename MmaAtom_, typename Epilogue_,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_M, int WARP_N, int WARP_K, int STAGES,
          bool DenseS2Opt, bool OverlapPrologue,
          typename GemmTypeTag, bool NonPersistent = false, bool WithC = false,
          bool PrefetchCInPrologue = false>
struct GemmKernel {
  // ---- Injected atoms / types ----
  using Element  = Element_;
  using G2SAtomA = G2SAtomA_;
  using G2SAtomB = G2SAtomB_;
  using S2RAtomA = S2RAtomA_;
  using S2RAtomB = S2RAtomB_;
  using MmaAtom  = MmaAtom_;
  using Epilogue = Epilogue_;
  using ElementOutput = typename Epilogue::ElementOutput;
  using CTile = epilogue::SharedCTile<ElementOutput, BLOCK_M, BLOCK_N>;

  static constexpr int kAbSlotBytes = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(Element);
  static constexpr bool kCanStageC = WithC && !OverlapPrologue && BLOCK_K == WARP_K &&
      CTile::kStorageBytes <= STAGES * kAbSlotBytes;
  static constexpr bool kUseCPrefetchPipeline = kCanStageC &&
      (STAGES >= 3 || PrefetchCInPrologue) && kAbSlotBytes % (BLOCK_M * 128) == 0;
  // S2 only changes C copy timing; retain its original shared-memory reader.
  static constexpr bool kReorderFP32CLoads = kUseCPrefetchPipeline && STAGES >= 3;
  static_assert(!PrefetchCInPrologue || kUseCPrefetchPipeline,
                "Prologue C prefetch requires the staged-C pipeline");

  // The bounds-checked N-tail store keeps its original C release schedule.
  static constexpr bool kReleaseCBeforeReuse = kCanStageC && !NonPersistent &&
      cutlass::platform::is_same_v<ElementOutput, cutlass::bfloat16_t> && Epilogue::kIsAlignedN;

  // Collective mainloop assembled from the injected copy / mma atoms.
  using Mainloop = mainloop::Mainloop<
      Element, G2SAtomA, G2SAtomB, S2RAtomA, S2RAtomB, MmaAtom,
      BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, WARP_K, STAGES, DenseS2Opt, OverlapPrologue,
      mainloop::DefaultBlockSync, kUseCPrefetchPipeline, ElementOutput, PrefetchCInPrologue>;

  static constexpr GemmType kGemmType = GemmTypeTag::value;

  static_assert(kGemmType == GemmType::Normal,
                "GemmKernel currently supports DenseGemm only");

  static constexpr int kMmaM = MmaAtom::kMmaM;
  static constexpr int kMmaN = MmaAtom::kMmaN;
  static constexpr int kMmaK = MmaAtom::kMmaK;
  static constexpr int kAccumPerThread = MmaAtom::kAccumPerThread;

  static constexpr int kWarpsM = BLOCK_M / WARP_M;
  static constexpr int kWarpsN = BLOCK_N / WARP_N;
  // WarpOnK: kWarpsK warp groups each cover WARP_K of the CTA's BLOCK_K.
  static constexpr int kWarpsK  = BLOCK_K / WARP_K;
  static constexpr int kWarpsMN = kWarpsM * kWarpsN;
  static constexpr int kThreads = kWarpsMN * kWarpsK * 32;

  static constexpr int kMmasPerWarpM = WARP_M / kMmaM;
  static constexpr int kMmasPerWarpN = WARP_N / kMmaN;
  static constexpr int kKSteps = BLOCK_K / kMmaK;

  static_assert(BLOCK_M % WARP_M == 0, "BLOCK_M must be a multiple of WARP_M");
  static_assert(BLOCK_N % WARP_N == 0, "BLOCK_N must be a multiple of WARP_N");
  static_assert(WARP_M % kMmaM == 0, "WARP_M must be a multiple of kMmaM");
  static_assert(WARP_N % kMmaN == 0, "WARP_N must be a multiple of kMmaN");
  static_assert(BLOCK_K % kMmaK == 0, "BLOCK_K must be a multiple of kMmaK");
  static_assert(BLOCK_K % WARP_K == 0, "BLOCK_K must be a multiple of WARP_K");
  static_assert(STAGES >= 2, "STAGES must be >= 2 for the async pipeline");

  using Params = DenseGemmParams<Element, ElementOutput, WithC>;

  // Shared memory: no padding (swizzled layout handled by AIU hardware)
  // A: STAGES * BLOCK_M * BLOCK_K elements
  // B: STAGES * BLOCK_N * BLOCK_K elements
  struct SharedStorage {
    alignas(128) Element smem[STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K];
  };

  static constexpr int SharedStorageSize = sizeof(SharedStorage);
  static constexpr int MaxThreadsPerBlock = kThreads;
  static constexpr int MinBlocksPerMultiprocessor = 1;

  // The WarpOnK reduction reuses the mainloop's A/B SMEM as float scratch.
  static constexpr int kSmemFloatCapacity =
      int(sizeof(SharedStorage) / sizeof(float));
  using WarpKReduce = epilogue::WarpKReduce<
      kWarpsK, kWarpsMN, kMmasPerWarpM, kMmasPerWarpN, kAccumPerThread,
      kSmemFloatCapacity>;

  using Accumulator = float[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread];
  using CommonParams = DenseGemmParams<Element, ElementOutput>;

  static __device__ __forceinline__ bool aligned_c(CommonParams const& p, ElementOutput const* c) {
    return c != nullptr && reinterpret_cast<uintptr_t>(c) % 16 == 0 && p.ldd % (16 / sizeof(ElementOutput)) == 0;
  }

  static __device__ __forceinline__ bool can_prefetch_c(CommonParams const& p, ElementOutput const* c) {
    return aligned_c(p, c) &&
        (math::ceil_div(p.K, BLOCK_K) >= STAGES || (PrefetchCInPrologue && p.K > 0));
  }

  // Return whether C was added from SMEM. Otherwise the direct epilogue reads it.
  static __device__ __forceinline__ bool try_add_c_from_smem(
      CommonParams const& p, ElementOutput const* c, char* smem,
      int m0, int n0, int warp_row, int warp_col, int lane, Accumulator& acc) {
    if constexpr (kCanStageC) {
      if (aligned_c(p, c)) {
        auto* tile = reinterpret_cast<ElementOutput*>(smem);
        if (!(kUseCPrefetchPipeline && can_prefetch_c(p, c))) {
          if (threadIdx.x < 32) CTile::load_async(tile, c, p.M, p.N, m0, n0);
          cutlass::arch::cp_async_fence();
          cutlass::arch::cp_async_wait<0>();
          __syncthreads();
        }
        CTile::template accumulate<typename MmaAtom::CLayout, kReorderFP32CLoads, Epilogue::kIsAlignedN>(
            tile, warp_row, warp_col, lane, acc);
        // Eligible BF16 stores release shared C before the next tile reuses it.
        if constexpr (!NonPersistent && !kReleaseCBeforeReuse) __syncthreads();
        return true;
      }
    }
    return false;
  }

  template <bool AddResidual>
  static __device__ __forceinline__ void finish_tile(
      CommonParams const& p, ElementOutput const* c, ElementOutput const* bias, char* smem,
      int m0, int n0, int warp_row, int warp_col, int warp_k, int lane, Accumulator& acc) {
    if constexpr (WithC) {
      if (try_add_c_from_smem(p, c, smem, m0, n0, warp_row, warp_col, lane, acc)) {
        Epilogue::template store_with_c<false>(
            m0, n0, warp_row, warp_col, lane, p.ptr_D, p.ldd, p.M, p.N, acc);
      } else if (warp_k == 0) {
        Epilogue::template store_with_c<true>(
            m0, n0, warp_row, warp_col, lane, p.ptr_D, p.ldd, p.M, p.N, acc, c);
      }
    } else if (warp_k == 0) {
      if (bias != nullptr) Epilogue::add_row_bias(n0, warp_col, lane, p.N, bias, acc);
      if constexpr (AddResidual) Epilogue::add_residual(m0, n0, warp_row, warp_col, lane, p.ptr_D, p.ldd, p.M, p.N, acc);
      Epilogue::store(m0, n0, warp_row, warp_col, lane, p.ptr_D, p.ldd, p.M, p.N, acc);
    }
  }

  static_assert(kKSteps >= 2, "kKSteps must be >= 2 for G2S pipeline interleaving");

  template <bool AddResidual = false>
  __device__ void operator()(Params const& params, char* smem, const ElementOutput* bias = nullptr) {
    if constexpr (WithC)
      run<AddResidual>(params.common, smem, params.ptr_C, nullptr);
    else
      run<AddResidual>(params, smem, nullptr, bias);
  }

  // The with-C entry appends a source pointer to the original launch ABI.
  // The no-C specialization retains the original scheduler, mainloop and K reduction.
  template <bool AddResidual>
  __device__ __forceinline__ void run(DenseGemmParams<Element, ElementOutput> const& params,
                                       char* smem, ElementOutput const* ptr_C, ElementOutput const* bias) {
    using Scheduler = DenseGemmScheduler<BLOCK_M, BLOCK_N>;
    Scheduler scheduler(params.scheduler);

    int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    int lane = threadIdx.x % 32;
    int warp_mn  = warp_id % kWarpsMN;
    int warp_k   = warp_id / kWarpsMN;
    int warp_row = warp_mn / kWarpsN;
    int warp_col = warp_mn % kWarpsN;

    typename Mainloop::Params ml_params{
        params.ptr_A, params.ptr_B, params.M, params.N, params.K,
        params.lda, params.ldb};
    if constexpr (kUseCPrefetchPipeline)
      ml_params.c = {can_prefetch_c(params, ptr_C) ? ptr_C : nullptr, smem};

    if constexpr (NonPersistent) {
      static_assert(!OverlapPrologue, "One-tile CTAs do not overlap the next tile");
      // Keep the persistent scheduler's M-pair swizzle. Changing to a plain
      // N-major 2D grid can lose B locality even when all tiles fit one wave.
      // The host launches exactly num_blocks CTAs, so no fetch/loop is needed.
      uint32_t m_block = 0, n_block = 0;
      scheduler.get_swizzled_block_idx(scheduler.num_aligned_m_blocks,
                                       int(blockIdx.x), m_block, n_block);
      const int m_offset = int(m_block) * BLOCK_M;
      const int n_offset = int(n_block) * BLOCK_N;
      float accum[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread] = {};
      Mainloop::run(ml_params, smem, warp_id, warp_row, warp_col, warp_k,
                    m_offset, n_offset, accum);
      WarpKReduce::run(accum, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);
      finish_tile<AddResidual>(params, ptr_C, bias, smem, m_offset, n_offset, warp_row, warp_col, warp_k, lane, accum);
    } else if constexpr (OverlapPrologue) {
      // --- Overlap path: hoist first tile's stage-0 G2S, then interleave
      //     next-tile prologue with current-tile epilogue. ---
      uint32_t m_block = 0, n_block = 0;
      bool tile_valid = scheduler.fetch_next_work(m_block, n_block);
      int m_offset = static_cast<int>(m_block) * BLOCK_M;
      int n_offset = static_cast<int>(n_block) * BLOCK_N;

      // Hoist first tile's stage-0 G2S
      if (tile_valid) {
        Mainloop::issue_prologue_stage0(smem, warp_id, ml_params, m_offset, n_offset);
      }

      while (tile_valid) {
        float accum[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread] = {};
        Mainloop::run(ml_params, smem, warp_id, warp_row, warp_col, warp_k,
                      m_offset, n_offset, accum);
        WarpKReduce::run(accum, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);

        // Fetch next tile + issue its stage-0 (overlaps epilogue below)
        tile_valid = scheduler.fetch_next_work(m_block, n_block);
        int m_next = static_cast<int>(m_block) * BLOCK_M;
        int n_next = static_cast<int>(n_block) * BLOCK_N;
        if (tile_valid) {
          Mainloop::issue_prologue_stage0(smem, warp_id, ml_params, m_next, n_next);
        }

        // Epilogue (NoTsm: no SMEM usage, safe to run with G2S in flight)
        finish_tile<AddResidual>(params, ptr_C, bias, smem, m_offset, n_offset, warp_row, warp_col, warp_k, lane, accum);
        m_offset = m_next;
        n_offset = n_next;
      }
    } else {
      // --- Original non-overlap path (unchanged logic) ---
      uint32_t m_block = 0, n_block = 0;
      while (scheduler.fetch_next_work(m_block, n_block)) {
        if constexpr (kReleaseCBeforeReuse) {
          // The first tile has no C readers to wait for. Later tiles must
          // release shared C before the A/B prologue overwrites its storage.
          if (scheduler.current_iter > 1 && aligned_c(params, ptr_C)) __syncthreads();
        }
        int m_offset = static_cast<int>(m_block) * BLOCK_M;
        int n_offset = static_cast<int>(n_block) * BLOCK_N;
        float accum[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread] = {};
        Mainloop::run(ml_params, smem, warp_id, warp_row, warp_col, warp_k,
                      m_offset, n_offset, accum);
        WarpKReduce::run(accum, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);
        finish_tile<AddResidual>(params, ptr_C, bias, smem, m_offset, n_offset, warp_row, warp_col, warp_k, lane, accum);
      }
    }
  }
};

} // namespace kernel
} // namespace deep_gemm
