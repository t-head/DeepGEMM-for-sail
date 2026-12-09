#pragma once
#include <type_traits>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

// #include <iostream>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/cute_free/epilogue/epilogue_traits.cuh>
#include <deep_gemm/common/types.cuh>
#include <hggc_fp8.h>
// #include <../common/utils.cuh>

#include <cutlass/cutlass.h>
#include <cutlass/workspace.h>
#include <cutlass/fast_math.h>
#include <cutlass/kernel_hardware_info.hpp>
#include <cutlass/epilogue/collective/detail.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/pipeline/pipeline.hpp>
#include <cute/tensor.hpp>
#include <cutlass/trace.h>
#include <cute/ppu_util.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/numeric_types.h>
#include <cute/tensor.hpp>
#include <cutlass/numeric_conversion.h>
#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cutlass/epilogue/fusion/ppu_callbacks.hpp>
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>
#include <deep_gemm/common/utils_cutlass3.cuh>
#include <deep_gemm/tix/utils.cuh>
#include <cutlass/gemm/collective/ppu_mma_aiu_multistage_with_scale.hpp>
#include <deep_gemm/impls/fp8_bias_pipeline.cuh>
namespace deep_gemm {
using namespace cute;
using cutlass::KernelHardwareInfo;

// The row bias has one value per output column. Read one BF16 pair for each
// thread's N fragment and reuse it across the accumulator's M fragments.
template <class Base, bool RowFirst = false>
struct Fp8RowBiasEpilogue : Base {
  using Vector = typename Base::VectorType;
  using Output = typename Base::ElementD;
  using Traits = epilogue::EpilogueElementTraits<Output>;
  static_assert(sizeof(Vector) == sizeof(typename Traits::PackedType));

  typename Base::Params args;

  CUTLASS_DEVICE Fp8RowBiasEpilogue(
      const typename Base::Params& params,
      const typename Base::SharedStorage& storage = typename Base::SharedStorage{})
      : Base(params, storage), args(params) {}

  CUTLASS_DEVICE bool is_source_needed() const { return true; }

  template <class Problem, class Tile, class Coord, class Engine, class Layout,
            class Mma, class Residue>
  CUTLASS_DEVICE void operator()(const Problem& problem, const Tile& tile, const Coord& block,
                                 const Tensor<Engine, Layout>& accum, const Mma& mma,
                                 const Residue& residue, int thread, char*) {
    auto dst = make_tensor(make_gmem_ptr(args.ptr_D),
                           make_shape(get<0>(problem), get<1>(problem), get<3>(problem)), args.dD);
    auto tiles = local_tile(dst, tile, make_coord(_, _, _), Step<_1, _1, Underscore>{});
    auto gdst = tiles(_, _, get<0>(block), get<1>(block), get<3>(block));
    auto mma_thread = mma.get_thread_slice(thread);
    auto frag = mma_thread.partition_C(gdst);
    auto pos = mma_thread.partition_C(make_identity_tensor(shape(gdst)));
    static_assert(decltype(size<0>(shape<0>(frag)))::value == Base::kOutputAlignment);
    const int64_t col_start = int64_t(get<1>(block)) * size<1>(tile);
    if constexpr (RowFirst) {
      if (get<0>(residue) >= size<0>(tile))
        store_rows_first<false>(frag, pos, accum, residue, col_start);
      else
        store_rows_first<true>(frag, pos, accum, residue, col_start);
    } else {
      if (get<0>(residue) >= size<0>(tile))
        store_columns_first<false>(frag, pos, accum, residue, col_start);
      else
        store_columns_first<true>(frag, pos, accum, residue, col_start);
    }
  }

  template <bool CheckRows, class Frag, class Pos, class Accum, class Residue>
  CUTLASS_DEVICE void store_columns_first(Frag& frag, const Pos& pos, const Accum& accum,
                                         const Residue& residue, int64_t col_start) {
    CUTLASS_PRAGMA_UNROLL
    for (int wn = 0; wn < size<2>(frag); ++wn) {
      CUTLASS_PRAGMA_UNROLL
      for (int nn = 0; nn < size<2>(shape<0>(frag)); ++nn) {
        const auto first = make_coord(_0{}, _0{}, nn);
        const int col = get<1>(pos(first, _0{}, wn));
        if (Base::kIsAlignedN || col < get<1>(residue)) {
          const uint32_t bias = *reinterpret_cast<const uint32_t*>(args.ptr_C + col_start + col);
          const float first_bias = __uint_as_float(bias << 16);
          const float second_bias = __uint_as_float(bias & 0xffff0000u);
          CUTLASS_PRAGMA_UNROLL
          for (int wm = 0; wm < size<1>(frag); ++wm) {
            CUTLASS_PRAGMA_UNROLL
            for (int mm = 0; mm < size<1>(shape<0>(frag)); ++mm) {
              const auto index = make_coord(_0{}, mm, nn);
              if (!CheckRows || get<0>(pos(index, wm, wn)) < get<0>(residue)) {
                const auto value = Traits::cvt_pack(
                    accum(make_coord(_1{}, mm, nn), wm, wn) + second_bias,
                    accum(index, wm, wn) + first_bias);
                *reinterpret_cast<uint32_t*>(frag(make_coord(_, mm, nn), wm, wn).data().get()) = value;
              }
            }
          }
        }
      }
    }
  }

  template <bool CheckRows, class Frag, class Pos, class Accum, class Residue>
  CUTLASS_DEVICE void store_rows_first(Frag& frag, const Pos& pos, const Accum& accum,
                                      const Residue& residue, int64_t col_start) {
    constexpr int kPairs = decltype(size<2>(shape<0>(frag)))::value;
    CUTLASS_PRAGMA_UNROLL
    for (int wn = 0; wn < size<2>(frag); ++wn) {
      float low[kPairs], high[kPairs];
      bool valid[kPairs];
      CUTLASS_PRAGMA_UNROLL
      for (int nn = 0; nn < kPairs; ++nn) {
        const int col = get<1>(pos(make_coord(_0{}, _0{}, nn), _0{}, wn));
        valid[nn] = Base::kIsAlignedN || col < get<1>(residue);
        const uint32_t pair = valid[nn] ? *reinterpret_cast<const uint32_t*>(args.ptr_C + col_start + col) : 0u;
        low[nn] = __uint_as_float(pair << 16);
        high[nn] = __uint_as_float(pair & 0xffff0000u);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int wm = 0; wm < size<1>(frag); ++wm) {
        CUTLASS_PRAGMA_UNROLL
        for (int mm = 0; mm < size<1>(shape<0>(frag)); ++mm) {
          CUTLASS_PRAGMA_UNROLL
          for (int nn = 0; nn < kPairs; ++nn) {
            const auto index = make_coord(_0{}, mm, nn);
            if (valid[nn] && (!CheckRows || get<0>(pos(index, wm, wn)) < get<0>(residue))) {
              const auto value = Traits::cvt_pack(
                  accum(make_coord(_1{}, mm, nn), wm, wn) + high[nn],
                  accum(index, wm, wn) + low[nn]);
              *reinterpret_cast<uint32_t*>(frag(make_coord(_, mm, nn), wm, wn).data().get()) = value;
            }
          }
        }
      }
    }
  }


};

template <
  class ProblemShape_,
  class CollectiveMainloop_,
  class CollectiveEpilogue_,
  class TileScheduler_,
  bool kEnableSboOverlap = false,
  bool kUseNStageKernel = false,
  bool kUseReplicaWeights = false
>
class DeepGemmUniversal;

template <
  class ProblemShape_,
  class CollectiveMainloop_,
  class CollectiveEpilogue_,
  class TileScheduler_,
  bool kEnableSboOverlap,
  bool kUseReplicaWeights
>
class DeepGemmUniversal<
  ProblemShape_,
  CollectiveMainloop_,
  CollectiveEpilogue_,
  TileScheduler_,
  kEnableSboOverlap,
  false,
  kUseReplicaWeights
> {
public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  static_assert(cute::rank(ProblemShape{}) == 3 or cute::rank(ProblemShape{}) == 4,
    "ProblemShape{} should be <M,N,K> or <M,N,K,L>");
  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using TileShape = typename CollectiveMainloop::TileShape;
  using TiledMma  = typename CollectiveMainloop::TiledMma;
  using ArchTag   = typename CollectiveMainloop::ArchTag;
  using ElementA  = typename CollectiveMainloop::ElementA;
  using StrideA   = typename CollectiveMainloop::StrideA;
  using ElementB  = typename CollectiveMainloop::ElementB;
  using StrideB   = typename CollectiveMainloop::StrideB;
  using ElementScale  = typename CollectiveMainloop::ElementScale;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using StrideC  = typename CollectiveEpilogue::StrideC;
  using ElementD = typename CollectiveEpilogue::ElementD;
  using StrideD  = typename CollectiveEpilogue::StrideD;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileScheduler = TileScheduler_;
  using TileSchedulerArguments = typename TileScheduler::Arguments;
  using TileSchedulerParams = typename TileScheduler::Params;
  using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;

  using LayoutSFA  =  typename CollectiveMainloop::LayoutSFA;
  static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));

  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
  static constexpr uint32_t NumMmaWarpGroups = 1;
  static constexpr uint32_t N_PREFETCH_CACHELINE = cute::ceil_div(TileScheduler::kNumGroups, 32); // numGroups * sizeof(int) / 128 Byte = cacheline

  // Kernel level shared memory storage
  struct SharedStorage {
    // Mainloop and epilogue don't use smem concurrently since kernel is non-persistent, so we can use a union
    union SharedTensorStorage {
      using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
      using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;

      MainloopSharedStorage mainloop;
      EpilogueSharedStorage epilogue;
    } tensors;
  };
  static constexpr int SharedStorageSize = sizeof(SharedStorage);

  // Device side arguments
  struct StandardArguments {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
    int32_t* signal{nullptr};
  };

  struct ExtendedArguments {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
    int32_t* signal{nullptr};
    ElementB const* rhs_replicas{nullptr};
    ElementScale const* rhs_replica_scales{nullptr};
    uint32_t num_master_groups{0};
  };
  using Arguments = std::conditional_t<kUseReplicaWeights, ExtendedArguments, StandardArguments>;

  // Kernel entry point API
  struct StandardParams {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopParams mainloop{};
    EpilogueParams epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerParams scheduler{};
    void* workspace{nullptr};
    int32_t* signal{nullptr};
  };

  struct ExtendedParams {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopParams mainloop{};
    EpilogueParams epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerParams scheduler{};
    void* workspace{nullptr};
    int32_t* signal{nullptr};
    ElementB const* rhs_replicas{nullptr};
    ElementScale const* rhs_replica_scales{nullptr};
    uint32_t num_master_groups{0};
  };
  using Params = std::conditional_t<kUseReplicaWeights, ExtendedParams, StandardParams>;


  // Convert to underlying arguments. In this case, a simple copy for the aliased type.
  static
  Params
  to_underlying_arguments(Arguments const& args, void* workspace, int* grouped_layout) {
    CUTLASS_TRACE_HOST("to_underlying_arguments():");
    auto problem_shape = args.problem_shape;
    if constexpr (cutlass::gemm::kernel::detail::Has_SwapAB_v<CollectiveMainloop>) {
      // swap M/N
      cute::get<0>(problem_shape) = cute::get<1>(args.problem_shape);
      cute::get<1>(problem_shape) = cute::get<0>(args.problem_shape);
    }
    auto problem_shape_MNKL = cute::append<4>(problem_shape, 1);
    // Get SM count if needed, otherwise use user supplied SM count
    int sm_count = args.hw_info.cu_count;
    if (sm_count <= 0) {
      CUTLASS_TRACE_HOST("  WARNING: Arguments do not include a valid SM count.\n"
          "  For optimal performance, populate the arguments KernelHardwareInfo struct with the SM count.");
      sm_count = KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
    }

    CUTLASS_TRACE_HOST("to_underlying_arguments(): Setting persistent grid SM count to " << sm_count);

    KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};

    // Calculate workspace pointers
    uint8_t* workspace_ptr = reinterpret_cast<uint8_t*>(workspace);
    size_t workspace_offset = 0;
    void* scheduler_workspace = workspace_ptr;
    workspace_offset += TileScheduler::template get_workspace_size<ProblemShape, ElementAccumulator>(
      args.scheduler, args.problem_shape, args.hw_info, NumMmaWarpGroups);
    workspace_offset = cutlass::round_nearest(workspace_offset,  cutlass::MinWorkspaceAlignment);
    void* epilogue_workspace = workspace_ptr + workspace_offset;
    workspace_offset += CollectiveEpilogue::get_workspace_size(args.problem_shape, args.epilogue);
    workspace_offset = cutlass::round_nearest(workspace_offset,  cutlass::MinWorkspaceAlignment);
    void* mainloop_workspace = nullptr;
    // Precompute the sub tiles numbers in epilogue, pass into tile scheduler.  Therefore it will be used
    // in separate reduction scheme for streamk case, NumEpilogueSubTiles default value is 1, which means
    // subtile will not be used, therefore separate reduction will not be enabled.
    constexpr uint32_t NumEpilogueSubTiles = 1; //CollectiveEpilogue::get_store_pipe_increment(TileShape{});
    TileSchedulerParams scheduler = TileScheduler::to_underlying_arguments(grouped_layout,
      problem_shape_MNKL, TileShape{}, ClusterShape{}, hw_info, args.scheduler, scheduler_workspace, NumEpilogueSubTiles);
    Params result{
      args.mode,
      problem_shape,
      CollectiveMainloop::to_underlying_arguments(args.problem_shape, args.mainloop, mainloop_workspace),
      CollectiveEpilogue::to_underlying_arguments(args.problem_shape, args.epilogue, epilogue_workspace),
      hw_info,
      scheduler,
      workspace,
      args.signal
    };
    if constexpr (kUseReplicaWeights) {
      result.rhs_replicas = args.rhs_replicas;
      result.rhs_replica_scales = args.rhs_replica_scales;
      result.num_master_groups = args.num_master_groups;
    }
    return result;
  }

  static bool
  can_implement(Arguments const& args) {
    bool implementable = (args.mode == GemmUniversalMode::kGemm) or
        (args.mode == GemmUniversalMode::kBatched && cute::rank(ProblemShape{}) == 4);
    if (!implementable) {
      CUTLASS_TRACE_HOST("  CAN IMPLEMENT: Arguments or Problem Shape don't meet the requirements.\n");
      return implementable;
    }
    implementable &= TileScheduler::can_implement(args.scheduler);
    return implementable;
  }

  static size_t
  get_workspace_size(Arguments const& args) {
    return 0;
  }

  static cutlass::Status
  initialize_workspace(Arguments const& args, void* workspace = nullptr, hggcStream_t stream = nullptr,
    cutlass::HostAdapter* host_adapter = nullptr) {
    return cutlass::Status::kSuccess;
  }

  // Computes the kernel launch grid shape based on runtime parameters
  static dim3
  get_grid_shape(Params const& params) {
    return dim3(params.hw_info.cu_count, 1, 1);
  }

  static dim3
  get_block_shape() {
    return dim3(MaxThreadsPerBlock, 1, 1);
  }

  CUTLASS_DEVICE
  void
  operator()(Params const& params, char* smem_buf) {
    using namespace cute;
    using X = Underscore;
    int warp_idx = cutlass::canonical_warp_idx_sync();
    if (TileScheduler::GEMM_TYPE == GemmType::MGroupedMasked) {
      // group is small 8|16, just prefetch one cacheline
      __ppu_prefetch_KSD((void*)(params.scheduler.grouped_layout));
    } else if (TileScheduler::GEMM_TYPE == GemmType::MGroupedNoPad) {
      // each warp prefetch one cacheline
      if (warp_idx < N_PREFETCH_CACHELINE) {
        __ppu_prefetch_KSD((void*)(params.scheduler.grouped_layout + (warp_idx<<5)));
      }
    }

    TileScheduler deep_scheduler{params.scheduler};

    // Preconditions
    CUTE_STATIC_ASSERT(is_static<TileShape>::value);


    // Kernel level shared memory storage
    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    // Separate out problem shape for convenience
    // Optionally append 1s until problem shape is rank-4 in case its is only rank-3 (MNK)
    auto problem_shape_MNKL = append<4>(params.problem_shape, Int<1>{});
    auto M = get<0>(problem_shape_MNKL);
    auto N = get<1>(problem_shape_MNKL);
    auto K = get<2>(problem_shape_MNKL);
    auto L = get<3>(problem_shape_MNKL);

    // Preconditions
    static_assert(cute::rank(StrideA{}) == 3, "StrideA must be rank-3: [M, K, L]. If batch mode is not needed, set L stride to Int<0>.");
    static_assert(cute::rank(StrideB{}) == 3, "StrideB must be rank-3: [N, K, L]. If batch mode is not needed, set L stride to Int<0>.");
    static_assert(cute::rank(StrideC{}) == 3, "StrideC must be rank-3: [M, N, L]. If batch mode is not needed, set L stride to Int<0>.");
    static_assert(cute::rank(StrideD{}) == 3, "StrideD must be rank-3: [M, N, L]. If batch mode is not needed, set L stride to Int<0>.");

    // Get the appropriate blocks for this thread block -- potential for thread block locality
    int thread_idx = int(threadIdx.x);
    auto blk_shape = TileShape{}; // (BLK_M,BLK_N,BLK_K)
    auto strides = make_stride(make_stride(_0{}, _1{}), make_stride(_0{}, M));
    int first_stage = -1;
    uint32_t m_block_idx, n_block_idx;
    #pragma clang loop licm(disable)
    while (deep_scheduler.fetch_next_work(m_block_idx, n_block_idx)) {
      auto m_coord = m_block_idx;
      auto n_coord = n_block_idx;
      auto l_coord = 0;
      M = deep_scheduler.curr_problem_m();
      auto offset_scalea = deep_scheduler.curr_offset_scalea();
      auto scale_offset_b = deep_scheduler.curr_offset_b(m_block_idx);
      const auto offset_a = deep_scheduler.curr_offset_a(get<2>(params.mainloop.dA));
      auto offset_b = deep_scheduler.curr_offset_b(m_block_idx, get<2>(params.mainloop.dB));
      const ElementA* ptr_A = reinterpret_cast<const ElementA*>(params.mainloop.ptr_A) + offset_a;
      const ElementB* weight_base = reinterpret_cast<const ElementB*>(params.mainloop.ptr_B);
      const ElementScale* scale_base = reinterpret_cast<const ElementScale*>(params.mainloop.ptr_scale_B);
      if constexpr (kUseReplicaWeights) {
        const uint32_t expert = deep_scheduler.curr_group_idx;
        if (expert >= params.num_master_groups) {
          offset_b = int64_t(expert - params.num_master_groups) * N * K;
          scale_offset_b = offset_b;
          weight_base = params.rhs_replicas;
          scale_base = params.rhs_replica_scales;
        }
      }
      const ElementB* ptr_B = weight_base + offset_b;
      const ElementScale* ptr_scale_A = reinterpret_cast<const ElementScale*>(params.mainloop.ptr_scale_A) + offset_scalea;
      // Each expert owns ceil(N/128) * ceil(K/128) scale blocks.
      const auto expert_idx = scale_offset_b / (int64_t(N) * int64_t(K));
      const auto scale_stride_b = int64_t(cute::ceil_div(N, 128)) * cute::ceil_div(K, 128);
      const ElementScale* ptr_scale_B = scale_base + expert_idx * scale_stride_b;
      const LayoutSFA layout_SFA = [&] {
        if constexpr (cute::is_static<decltype(stride<1>(LayoutSFA{}))>::value) {
          // Dense K-major A scales already carry the contiguous K-group stride.
          return params.mainloop.layout_SFA;
        } else {
          auto mk_layout = make_layout(
            make_shape(make_shape(Int<1>{}, M),
                       make_shape(Int<128>{}, cute::ceil_div(K, 128))),
            strides);
          return make_layout(append(shape(mk_layout), L),
                             append(stride(mk_layout), size(filter_zeros(mk_layout))));
        }
      }();

      auto blk_coord_mnkl = make_coord(m_coord, n_coord, _, l_coord);
      CollectiveMainloop collective_mainloop;
      // update actual global ptr offset
      MainloopParams update_params = {
        ptr_A, params.mainloop.dA, ptr_B, params.mainloop.dB, 4,
        ptr_scale_A, layout_SFA,
        ptr_scale_B, params.mainloop.layout_SFB
      };
      problem_shape_MNKL = ProblemShape{M, N, K, L};
      auto load_inputs = collective_mainloop.load_init(problem_shape_MNKL, blk_coord_mnkl, update_params);
      static_assert(cute::tuple_size_v<decltype(load_inputs)> >= 2, "Output of load_init must have at least two elements (A, B)");

      Tensor gA = get<0>(load_inputs);
      Tensor gB = get<1>(load_inputs);
      // Compute tile residues for predication
      auto m_max_coord = M - size<0>(gA) * get<0>(blk_coord_mnkl);                             // M - BLK_M * m_coord
      auto n_max_coord = N - size<0>(gB) * get<1>(blk_coord_mnkl);                             // N - BLK_N * n_coord
      auto k_residue   = K - size<1>(gA) * size<2>(gA);                                        // K - BLK_K * k_coord_max
      auto residue_mnk = make_tuple(m_max_coord, n_max_coord, k_residue);
      // Allocate the tiled_mma and the accumulators for the (M,N) blk_shape
      TiledMma tiled_mma;
      Tensor accumulators = partition_fragment_C(tiled_mma, take<0,2>(blk_shape)); // (MMA,MMA_M,MMA_N)
      clear(accumulators);

      auto k_tile_iter  = cute::make_coord_iterator(shape<2>(gA));
      int  k_tile_count = size<2>(gA);

      // Perform the collective scoped MMA
      if constexpr (is_bias_pipeline<CollectiveMainloop>::value) {
        // Peek without advancing the scheduler used by this tile's epilogue.
        auto ahead = deep_scheduler;
        uint32_t next_m = 0, next_n = 0;
        const bool valid = ahead.fetch_next_work(next_m, next_n);
        auto next_coord = make_coord(next_m, next_n, _, 0);
        auto next = collective_mainloop.load_init(problem_shape_MNKL, next_coord, update_params);
        collective_mainloop.run_bias(update_params, load_inputs, accumulators,
            k_tile_iter, k_tile_count, thread_idx, smem_buf, next, valid, first_stage);
      } else {
        collective_mainloop(
          update_params,
          load_inputs,
          accumulators,
          k_tile_iter, k_tile_count,
          thread_idx,
          smem_buf
        );
      }
      // update params.epilogue for ptrC and ptrD
      auto params_epilogue_local = params.epilogue;
      params_epilogue_local.ptr_D += deep_scheduler.curr_offset_c(cute::get<2>(params_epilogue_local.dD));
      // Epilogue and write to gD
      CollectiveEpilogue epilogue{params_epilogue_local, shared_storage.tensors.epilogue};
      epilogue(
        problem_shape_MNKL,
        blk_shape,
        blk_coord_mnkl,
        accumulators,
        tiled_mma,
        residue_mnk,
        thread_idx,
        (char*)&shared_storage.tensors.epilogue
      );
      if constexpr(kEnableSboOverlap && TileScheduler::GEMM_TYPE == GemmType::MGroupedMasked) {
        cp_async_wait<0>();
        __syncthreads();

        if (threadIdx.x == 0) {
          tix::atomic_add_release_global(params.signal + deep_scheduler.curr_group_idx
                  * math::ceil_div(deep_scheduler.params.shape_m, TileScheduler::BLOCK_M) + m_block_idx, 1);
        }
      }
    } // Scheduler work fetch loop
  }
};

template <
  class ProblemShape_,
  class CollectiveMainloop_,
  class CollectiveEpilogue_,
  class TileScheduler_,
  bool kEnableSboOverlap
>
class DeepGemmUniversal<
  ProblemShape_,
  CollectiveMainloop_,
  CollectiveEpilogue_,
  TileScheduler_,
  kEnableSboOverlap,
  true,
  false
> {
public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  static_assert(cute::rank(ProblemShape{}) == 3 or cute::rank(ProblemShape{}) == 4,
    "ProblemShape{} should be <M,N,K> or <M,N,K,L>");
  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using TileShape = typename CollectiveMainloop::TileShape;
  using TiledMma  = typename CollectiveMainloop::TiledMma;
  using ArchTag   = typename CollectiveMainloop::ArchTag;
  using ElementA  = typename CollectiveMainloop::ElementA;
  using StrideA   = typename CollectiveMainloop::StrideA;
  using ElementB  = typename CollectiveMainloop::ElementB;
  using StrideB   = typename CollectiveMainloop::StrideB;
  using ElementScale  = typename CollectiveMainloop::ElementScale;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using StrideC  = typename CollectiveEpilogue::StrideC;
  using ElementD = typename CollectiveEpilogue::ElementD;
  using StrideD  = typename CollectiveEpilogue::StrideD;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileScheduler = TileScheduler_;
  using TileSchedulerArguments = typename TileScheduler::Arguments;
  using TileSchedulerParams = typename TileScheduler::Params;
  using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;

  using LayoutSFA  =  typename CollectiveMainloop::LayoutSFA;
  using LayoutSFB  =  typename CollectiveMainloop::LayoutSFB;
  static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));

  static constexpr int ScaleGranularityM = CollectiveMainloop::ScaleGranularityM;
  static constexpr int ScaleGranularityN = CollectiveMainloop::ScaleGranularityN;
  static constexpr int ScaleGranularityK = CollectiveMainloop::ScaleGranularityK;
  static constexpr int BlockM = size<0>(TileShape{});
  static constexpr int BlockN = size<1>(TileShape{});
  static constexpr int BlockK = size<2>(TileShape{});

  static constexpr int ScaleMsPerTile = CollectiveMainloop::ScaleMsPerTile;
  static constexpr int ScaleNsPerTile = CollectiveMainloop::ScaleNsPerTile;
  static constexpr int ScaleKsPerTile = CollectiveMainloop::ScaleKsPerTile;

  static constexpr uint32_t MinBlocksPerMultiprocessor = ((BlockM == 64) && (BlockN == 128) && (BlockK == 128)) ? 4 : 1;
  static constexpr uint32_t NumMmaWarpGroups = 1;
  static constexpr uint32_t N_PREFETCH_CACHELINE = cute::ceil_div(TileScheduler::kNumGroups, 32); // numGroups * sizeof(int) / 128 Byte = cacheline
  static constexpr int N_EXPAND = KernelAiuMultistageOnN::N_EXPAND;
  static constexpr int Stages = TileScheduler::SHAPE_K < BlockK * DispatchPolicy::Stages ? TileScheduler::SHAPE_K / BlockK : DispatchPolicy::Stages;

  // Kernel level shared memory storage
  struct SharedStorage {
    // Mainloop and epilogue don't use smem concurrently since kernel is non-persistent, so we can use a union
    union SharedTensorStorage {
      using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
      using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
      MainloopSharedStorage mainloop;
      EpilogueSharedStorage epilogue;
    } tensors;
  };
  static constexpr int SharedStorageSize = sizeof(SharedStorage);

  // Device side arguments
  struct Arguments {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
    int32_t* signal{nullptr};
  };

  // Kernel entry point API
  struct Params {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopParams mainloop{};
    EpilogueParams epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerParams scheduler{};
    void* workspace{nullptr};
    int32_t* signal{nullptr};
  };

  //
  // Methods
  //

  // Convert to underlying arguments. In this case, a simple copy for the aliased type.
  static
  Params
  to_underlying_arguments(Arguments const& args, void* workspace, int* grouped_layout) {
    CUTLASS_TRACE_HOST("to_underlying_arguments():");

    auto problem_shape = args.problem_shape;
    if constexpr (cutlass::gemm::kernel::detail::Has_SwapAB_v<CollectiveMainloop>) {
      // swap M/N
      cute::get<0>(problem_shape) = cute::get<1>(args.problem_shape);
      cute::get<1>(problem_shape) = cute::get<0>(args.problem_shape);
    }
    auto problem_shape_MNKL = cute::append<4>(problem_shape, 1);

    // Get SM count if needed, otherwise use user supplied SM count
    int sm_count = args.hw_info.cu_count;
    if (sm_count <= 0) {
      CUTLASS_TRACE_HOST("  WARNING: Arguments do not include a valid SM count.\n"
          "  For optimal performance, populate the arguments KernelHardwareInfo struct with the SM count.");
      sm_count = KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
    }

    CUTLASS_TRACE_HOST("to_underlying_arguments(): Setting persistent grid SM count to " << sm_count);

    KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};

    // Calculate workspace pointers
    uint8_t* workspace_ptr = reinterpret_cast<uint8_t*>(workspace);
    size_t workspace_offset = 0;

    void* scheduler_workspace = workspace_ptr;
    workspace_offset += TileScheduler::template get_workspace_size<ProblemShape, ElementAccumulator>(
      args.scheduler, args.problem_shape, args.hw_info, NumMmaWarpGroups);
    workspace_offset = cutlass::round_nearest(workspace_offset,  cutlass::MinWorkspaceAlignment);

    void* epilogue_workspace = workspace_ptr + workspace_offset;
    workspace_offset += CollectiveEpilogue::get_workspace_size(args.problem_shape, args.epilogue);
    workspace_offset = cutlass::round_nearest(workspace_offset,  cutlass::MinWorkspaceAlignment);

    void* mainloop_workspace = nullptr;
    // Precompute the sub tiles numbers in epilogue, pass into tile scheduler.  Therefore it will be used
    // in separate reduction scheme for streamk case, NumEpilogueSubTiles default value is 1, which means
    // subtile will not be used, therefore separate reduction will not be enabled.
    constexpr uint32_t NumEpilogueSubTiles = 1; //CollectiveEpilogue::get_store_pipe_increment(TileShape{});
    TileSchedulerParams scheduler = TileScheduler::to_underlying_arguments(grouped_layout,
      problem_shape_MNKL, TileShape{}, ClusterShape{}, hw_info, args.scheduler, scheduler_workspace, NumEpilogueSubTiles);

    return {
      args.mode,
      problem_shape,
      CollectiveMainloop::to_underlying_arguments(args.problem_shape, args.mainloop, mainloop_workspace),
      CollectiveEpilogue::to_underlying_arguments(args.problem_shape, args.epilogue, epilogue_workspace),
      hw_info,
      scheduler,
      workspace,
      args.signal
    };
  }

  static bool
  can_implement(Arguments const& args) {
    bool implementable = (args.mode == GemmUniversalMode::kGemm) or
        (args.mode == GemmUniversalMode::kBatched && cute::rank(ProblemShape{}) == 4);
    if (!implementable) {
      CUTLASS_TRACE_HOST("CAN IMPLEMENT: Arguments or Problem Shape don't meet the requirements.\n");
      return implementable;
    }
    implementable &= TileScheduler::can_implement(args.scheduler);
    return implementable;
  }

  static size_t
  get_workspace_size(Arguments const& args) {
    return 0;
  }

  static cutlass::Status
  initialize_workspace(Arguments const& args, void* workspace = nullptr, hggcStream_t stream = nullptr,
    cutlass::HostAdapter* host_adapter = nullptr) {
    return cutlass::Status::kSuccess;
  }

  // Computes the kernel launch grid shape based on runtime parameters
  static dim3
  get_grid_shape(Params const& params) {
    return dim3(params.hw_info.cu_count, 1, 1);
  }

  static dim3
  get_block_shape() {
    return dim3(MaxThreadsPerBlock, 1, 1);
  }

  CUTLASS_DEVICE
  void
  operator()(Params const& params, char* smem_buf) {

    using namespace cute;
    using X = Underscore;

    int warp_idx = cutlass::canonical_warp_idx_sync();
    if (TileScheduler::GEMM_TYPE == GemmType::MGroupedMasked) {
      // group is small 8|16, just prefetch one cacheline
      __ppu_prefetch_KSD((void*)(params.scheduler.grouped_layout));
    } else if (TileScheduler::GEMM_TYPE == GemmType::MGroupedNoPad) {
      // each warp prefetch one cacheline
      if (warp_idx < N_PREFETCH_CACHELINE) {
        __ppu_prefetch_KSD((void*)(params.scheduler.grouped_layout + (warp_idx<<5)));
      }
    }

    TileScheduler deep_scheduler{params.scheduler};

    // Preconditions
    CUTE_STATIC_ASSERT(is_static<TileShape>::value);

    // Kernel level shared memory storage
    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    // Separate out problem shape for convenience
    // Optionally append 1s until problem shape is rank-4 in case its is only rank-3 (MNK)
    auto N = Int<TileScheduler::SHAPE_N>{};
    auto K = Int<TileScheduler::SHAPE_K>{};
    constexpr int L = 1;

    // Preconditions
    static_assert(cute::rank(StrideA{}) == 3, "StrideA must be rank-3: [M, K, L]. If batch mode is not needed, set L stride to Int<0>.");
    static_assert(cute::rank(StrideB{}) == 3, "StrideB must be rank-3: [N, K, L]. If batch mode is not needed, set L stride to Int<0>.");
    static_assert(cute::rank(StrideC{}) == 3, "StrideC must be rank-3: [M, N, L]. If batch mode is not needed, set L stride to Int<0>.");
    static_assert(cute::rank(StrideD{}) == 3, "StrideD must be rank-3: [M, N, L]. If batch mode is not needed, set L stride to Int<0>.");

    // Get the appropriate blocks for this thread block -- potential for thread block locality
    int thread_idx = int(threadIdx.x);
    auto blk_shape = TileShape{}; // (BLK_M,BLK_N,BLK_K)
    auto strides = make_stride(make_stride(_0{}, _1{}), make_stride(_0{}, get<0>(params.problem_shape)));

    uint32_t m_block_idx, n_block_idx;
    #pragma clang loop licm(disable)
    while (deep_scheduler.fetch_next_work(m_block_idx, n_block_idx)) {
      auto m_coord = m_block_idx;
      auto n_coord = n_block_idx * N_EXPAND;
      auto l_coord = 0;
      auto M = deep_scheduler.curr_problem_m();
      auto problem_shape_MNKL = ProblemShape{M, N, K, L};

      auto offset_scalea = deep_scheduler.curr_offset_scalea();
      const auto scale_offset_b = deep_scheduler.curr_offset_b(m_block_idx);
      const auto offset_a = deep_scheduler.curr_offset_a(get<2>(params.mainloop.dA));
      const auto offset_b = deep_scheduler.curr_offset_b(m_block_idx, get<2>(params.mainloop.dB));
      const ElementA* ptr_A = reinterpret_cast<const ElementA*>(params.mainloop.ptr_A) + offset_a;
      const ElementB* ptr_B = reinterpret_cast<const ElementB*>(params.mainloop.ptr_B) + offset_b;
      const ElementScale* ptr_scale_A = reinterpret_cast<const ElementScale*>(params.mainloop.ptr_scale_A) + offset_scalea;
      // Each expert owns ceil(N/128) * ceil(K/128) scale blocks.
      const auto expert_idx = scale_offset_b / (int64_t(N) * int64_t(K));
      const auto scale_stride_b = int64_t(cute::ceil_div(N, 128)) * cute::ceil_div(K, 128);
      const ElementScale* ptr_scale_B = reinterpret_cast<const ElementScale*>(params.mainloop.ptr_scale_B) +
                                        expert_idx * scale_stride_b;
      const LayoutSFA layout_SFA = [&] {
        if constexpr (cute::is_static<decltype(stride<1>(LayoutSFA{}))>::value) {
          // Dense K-major A scales already carry the contiguous K-group stride.
          return params.mainloop.layout_SFA;
        } else {
          auto mk_layout = make_layout(
            make_shape(make_shape(Int<1>{}, M),
                       make_shape(Int<128>{}, cute::ceil_div(K, 128))),
            strides);
          return make_layout(append(shape(mk_layout), L),
                             append(stride(mk_layout), size(filter_zeros(mk_layout))));
        }
      }();

      auto blk_coord_mnkl = make_coord(m_coord, n_coord, _, l_coord);
      CollectiveMainloop collective_mainloop;
      // update actual global ptr offset
      MainloopParams update_params = {
        ptr_A, params.mainloop.dA, ptr_B, params.mainloop.dB, 4,
        ptr_scale_A, layout_SFA,
        ptr_scale_B, params.mainloop.layout_SFB
      };

      auto load_inputs = collective_mainloop.load_init(problem_shape_MNKL, blk_coord_mnkl, update_params);

      static_assert(cute::tuple_size_v<decltype(load_inputs)> >= 2, "Output of load_init must have at least two elements (A, B)");

      Tensor gA = get<0>(load_inputs);
      Tensor gB = get<1>(load_inputs);

      // Compute tile residues for predication
      auto m_max_coord = M - size<0>(gA) * get<0>(blk_coord_mnkl);                             // M - BLK_M * m_coord
      auto n_max_coord = N - size<0>(gB) * get<1>(blk_coord_mnkl);                             // N - BLK_N * n_coord
      auto k_residue   = K - size<1>(gA) * size<2>(gA);                                        // K - BLK_K * k_coord_max
      auto residue_mnk = make_tuple(m_max_coord, n_max_coord, k_residue);

      // Allocate the tiled_mma and the accumulators for the (M,N) blk_shape
      TiledMma tiled_mma;
      Tensor accumulators = partition_fragment_C(tiled_mma, take<0,2>(blk_shape)); // (MMA,MMA_M,MMA_N)

      int k_tile_iter  = 0;
      int k_tile_count = size<2>(gA);

      using FrgTensorC = decltype(accumulators);
      FrgTensorC& accum = accumulators;

      using SmemLayoutA = typename CollectiveMainloop::SmemLayoutA;
      using SmemLayoutB = typename CollectiveMainloop::SmemLayoutB;
      using GmemTiledCopyA = typename CollectiveMainloop::GmemTiledCopyA;
      using GmemTiledCopyB = typename CollectiveMainloop::GmemTiledCopyB;
      using GmemTiledCopySFA = typename CollectiveMainloop::GmemTiledCopySFA;
      using SmemCopyAtomA = typename CollectiveMainloop::SmemCopyAtomA;
      using SmemCopyAtomB = typename CollectiveMainloop::SmemCopyAtomB;
      using TransformA = typename CollectiveMainloop::TransformA;
      using TransformB = typename CollectiveMainloop::TransformB;

      using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;

      GmemTiledCopyA& gmem_tiled_copy_A = collective_mainloop.gmem_tiled_copy_A;
      GmemTiledCopyB& gmem_tiled_copy_B = collective_mainloop.gmem_tiled_copy_B;
      GmemTiledCopySFA& gmem_tiled_copy_SFA = collective_mainloop.gmem_tiled_copy_SFA;

      // Construct shared memory tiles
      MainloopSharedStorage& storage = *reinterpret_cast<MainloopSharedStorage*>(smem_buf);
      Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
      Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)
      // Partition the copying of A and B tiles across the threads
      auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
      auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

      Tensor tAgA = gmem_thr_copy_A.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
      Tensor tAsA = gmem_thr_copy_A.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
      Tensor tBgB = gmem_thr_copy_B.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
      Tensor tBsB = gmem_thr_copy_B.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

      auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
      Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,_0{}));                     // (MMA,MMA_M,MMA_K)
      Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,_0{}));                     // (MMA,MMA_N,MMA_K)

      CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                     // MMA_M
      CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                     // MMA_N
      CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                      // MMA_K

      auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
      auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
      Tensor tCsA            = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));                  // (CPY,CPY_M,CPY_K,PIPE)
      Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA);                   // (CPY,CPY_M,CPY_K)
      CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // CPY_M
      CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));            // CPY_K

      auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
      auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
      Tensor tCsB            = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));                  // (CPY,CPY_N,CPY_K,PIPE)
      Tensor tCrB_copy_view  = smem_thr_copy_B.retile_D(tCrB);                   // (CPY,CPY_N,CPY_K)
      CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // CPY_N
      CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));            // CPY_K

      using SmemLayoutSFA = typename CollectiveMainloop::SmemLayoutSFA;
      using RealSmemLayoutSFA = typename CollectiveMainloop::RealSmemLayoutSFA;

      Tensor gSFA = get<2>(load_inputs);
      auto sSFA = make_tensor(cute::make_smem_ptr(storage.smem_SFA.data()), RealSmemLayoutSFA{});
      auto gmem_thr_copy_SFA = gmem_tiled_copy_SFA.get_slice(thread_idx);
      Tensor tSFAgSFA = gmem_thr_copy_SFA.partition_S(gSFA);
      Tensor tSFAsSFA = gmem_thr_copy_SFA.partition_D(sSFA);

      Tensor mSFB_nkl = make_tensor(make_gmem_ptr(update_params.ptr_scale_B), update_params.layout_SFB);          // (scale_n,k,l)
      Tensor gSFB_nkl = local_tile(mSFB_nkl, TileShape{}, make_coord(_,_,_), Step< X,_1,_1>{});     // (BLK_N,BLK_K,n,k,l)
      Tensor gSFB = gSFB_nkl(_,_,n_coord,_,l_coord);

      constexpr int K_TILE_COUNT = (K + BlockK - 1) / BlockK;
      auto k_tile_iter_reset = k_tile_iter;

      auto copy_to_tsm = [&](int k_pipe_write, int k_idx, int warp_idx) {
        if (warp_idx == 0) {
          copy(gmem_tiled_copy_A, tAgA(_,_,_,k_idx), tAsA(_,_,_,k_pipe_write));
        } else if (warp_idx == 1) {
          copy(gmem_tiled_copy_B, tBgB(_,_,_,k_idx), tBsB(_,_,_,k_pipe_write));
        } else if (warp_idx == 2) {
          copy(gmem_tiled_copy_SFA, tSFAgSFA(_,_,_,k_idx), tSFAsSFA(_,_,_,k_pipe_write));
        }
      };

      // Prologue, Start async loads for all pipes but the last
      CUTLASS_PRAGMA_UNROLL
      for (int k_pipe = 0; k_pipe < Stages; ++k_pipe) {
        if (k_tile_count > 0) {
          copy_to_tsm(k_pipe, k_tile_iter, warp_idx);
          ++k_tile_iter;
        }
        cp_async_fence();
        --k_tile_count;
      }
      auto k_tile_count_reset = k_tile_count;

    // Block scaling layout
    auto layout_sSFA_copy = make_layout(
      make_shape(
        shape<0>(SmemLayoutSFA{}),
        get<1>(TileShape{}),
        make_shape(
          shape<1>(SmemLayoutSFA{}),
          shape<2>(SmemLayoutSFA{}))
      ),
      make_stride(
        stride<0>(SmemLayoutSFA{}),
        _0{},
        make_stride(
          stride<1>(SmemLayoutSFA{}),
          stride<2>(SmemLayoutSFA{}))
      )
    );

      auto layout_gSFB_copy = make_layout(
        make_shape(get<0>(TileShape{}), shape<0>(gSFB), make_shape(shape<1>(gSFB), shape<2>(gSFB))),
        make_stride(_0{}, stride<0>(gSFB), make_stride(stride<1>(gSFB), stride<2>(gSFB)))
      );

      Tensor sSFA_copy = make_tensor(cute::make_smem_ptr(storage.smem_SFA.data()), layout_sSFA_copy);
      Tensor gSFB_copy = make_tensor(cute::make_gmem_ptr(gSFB.data()), layout_gSFB_copy);

      Tensor tCsSFA = tiled_mma.get_slice(thread_idx).partition_C(sSFA_copy);
      Tensor tCgSFB = tiled_mma.get_slice(thread_idx).partition_C(gSFB_copy);

      Tensor tCrSFA = make_fragment_like<ElementScale>(tCsSFA(_, _, _, _0{}));
      Tensor tCrSFB = make_fragment_like<ElementScale>(tCgSFB(_, _, _, _0{}));

      __ppu_prefetch_KSD((void*)(raw_pointer_cast(tCgSFB.data())));

      using EngineAccum =  typename FrgTensorC::engine_type;
      using LayoutAccum =  typename FrgTensorC::layout_type;
      cutlass::gemm::collective::MixAccumulation<EngineAccum, LayoutAccum, ElementAccumulator> accumulation(
        accum, CollectiveMainloop::ScalePromotionInterval, size<2>(tCrA));
      // Current pipe index in smem to read from
      int smem_pipe_read  = 0;
      // Current pipe index in smem to write to
      int smem_pipe_write = 0;

      Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
      Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);

      // Size of the register pipeline
      auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
      auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);

      // PREFETCH register pipeline
      if (K_BLOCK_MAX > 1) {
        // Wait until our first prefetched tile is loaded in
        cp_async_wait<Stages-1>();
        __syncthreads();

        // Prefetch the first rmem from the first k-tile
        copy(smem_tiled_copy_A, tCsA_p(_,_,_0{}), tCrA_copy_view(_,_,_0{}));
        copy(smem_tiled_copy_B, tCsB_p(_,_,_0{}), tCrB_copy_view(_,_,_0{}));
        copy(tCsSFA(_,_,_,make_coord(_0{}, _0{})), tCrSFA);
      }
      for (int n_iter = 0; n_iter < N_EXPAND; n_iter++) {
        clear(accumulators);
        auto blk_coord_mnkl = make_coord(m_coord, n_coord + n_iter, _, l_coord);
        Tensor gSFB = gSFB_nkl(_,_,n_coord + n_iter,_,l_coord);
        Tensor gSFB_copy = make_tensor(cute::make_gmem_ptr(gSFB.data()), layout_gSFB_copy);
        Tensor tCgSFB = tiled_mma.get_slice(thread_idx).partition_C(gSFB_copy);
        int k_iter = 0;
        CUTLASS_PRAGMA_NO_UNROLL
        while (k_tile_count > -(Stages)) {
          copy(tCgSFB(_,_,_,k_iter * BlockK), tCrSFB);
          ++k_iter;
          clear(accumulation());
          if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile == 1) {
            tCrSFA(_0{}) = tCrSFA(_0{}) * tCrSFB(_0{});
          }
          if constexpr (ScaleMsPerTile  > 1 && ScaleNsPerTile == 1) {
            ElementScale scale_b = tCrSFB(_0{});
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(filter_zeros(tCrSFA)); i++) {
              filter_zeros(tCrSFA)(i) = filter_zeros(tCrSFA)(i) * scale_b;
            }
          }
          if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile  > 1) {
            ElementScale scale_a = tCrSFA(_0{});
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(filter_zeros(tCrSFB)); i++) {
              filter_zeros(tCrSFB)(i) = filter_zeros(tCrSFB)(i) * scale_a;
            }
          }
          // Pipeline the outer products with a static for loop.
          //
          // Note, the for_each() function is required here to ensure `k_block` is of type Int<x>.
          for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto k_block) {
            if (k_block == K_BLOCK_MAX - 1) {
              // Slice the smem_pipe_read smem
              tCsA_p = tCsA(_,_,_,smem_pipe_read);
              tCsB_p = tCsB(_,_,_,smem_pipe_read);
            }
            // Load A, B shmem->regs for k_block+1
            auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;  // static
            copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
            copy(smem_tiled_copy_B, tCsB_p(_,_,k_block_next), tCrB_copy_view(_,_,k_block_next));

            CUTLASS_PRAGMA_UNROLL
            for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
              auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
              // Transform before compute
              cute::transform(tCrA(_,_,atom_idx), TransformA{});
              cute::transform(tCrB(_,_,atom_idx), TransformB{});
              // gemm for one tiled_mma atom on K
              cute::gemm(tiled_mma, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), accumulation());
            }

            if (k_block == K_BLOCK_MAX - 2) {
              // Commit the smem for smem_pipe_read
              if constexpr (Stages > 1) {
                cp_async_wait<Stages-2>();
              } else {
                cp_async_wait<Stages-1>();
              }
              __syncthreads();
              if (k_tile_count > 0 || n_iter < N_EXPAND - 1) {
                if (k_tile_iter >= K_TILE_COUNT) {
                  if (n_iter < N_EXPAND - 1) {
                    // load for next n_iter, avoid invalid page
                    tBgB.data() = tBgB.data() + K * BlockN;
                  }
                  k_tile_iter = k_tile_iter_reset;
                }
                copy_to_tsm(smem_pipe_write, k_tile_iter, warp_idx);
              }
              cp_async_fence();
              --k_tile_count;
              ++k_tile_iter;
              // Advance the pipe -- Doing it here accounts for K_BLOCK_MAX = 1 (no rmem pipe)
              ++smem_pipe_read;
              smem_pipe_read = (smem_pipe_read == Stages) ? 0 : smem_pipe_read;
              smem_pipe_write = smem_pipe_read;
            }
          }); // for_each
          // Block scale the accumulators with reg tensor `tCrSFA` and `tCrSFB`
          if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile == 1) {
            ElementScale scale_ab = tCrSFA(_0{});
            accumulation.scale(scale_ab);
          }
          if constexpr (ScaleMsPerTile  > 1 && ScaleNsPerTile == 1) {
            accumulation.scale(tCrSFA);
          }
          if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile  > 1) {
            accumulation.scale(tCrSFB);
          }
          if constexpr (ScaleMsPerTile  > 1 && ScaleNsPerTile  > 1) {
            accumulation.scale(tCrSFA, tCrSFB);
          }
          copy(tCsSFA(_,_,_,make_coord(_0{}, smem_pipe_read)), tCrSFA);
        } // while k_tile_count
         // update params.epilogue for ptrC and ptrD
        auto params_epilogue_local = params.epilogue;
        params_epilogue_local.ptr_C += deep_scheduler.curr_offset_c(cute::get<2>(params_epilogue_local.dC));
        params_epilogue_local.ptr_D += deep_scheduler.curr_offset_c(cute::get<2>(params_epilogue_local.dD));
        // Epilogue and write to gD
        CollectiveEpilogue epilogue{params_epilogue_local, shared_storage.tensors.epilogue};
        epilogue(
          problem_shape_MNKL,
          blk_shape,
          blk_coord_mnkl,
          accumulators,
          tiled_mma,
          residue_mnk,
          thread_idx,
          (char*)&shared_storage.tensors.epilogue
        );
        if (n_iter < N_EXPAND - 1) {
          k_tile_count = k_tile_count_reset;
          cp_async_wait<Stages-1>();
          __syncthreads();
          // Prefetch the first rmem from the first k-tile
          copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
          copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
        }
      } // for n_iter

      if constexpr(kEnableSboOverlap && TileScheduler::GEMM_TYPE == GemmType::MGroupedMasked) {
        cp_async_wait<0>();
        __syncthreads();

        if (threadIdx.x == 0) {
          tix::atomic_add_release_global(params.signal + deep_scheduler.curr_group_idx
                  * math::ceil_div(deep_scheduler.params.shape_m, TileScheduler::BLOCK_M) + m_block_idx, 1);
        }
      }
    } // Scheduler work fetch loop
  }
};

};  // namespace deep_gemm
#pragma clang diagnostic pop
