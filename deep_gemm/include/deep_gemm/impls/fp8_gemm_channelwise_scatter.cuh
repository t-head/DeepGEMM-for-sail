#pragma once
#ifndef MM_FP8_PACKED_L2
#define MM_FP8_PACKED_L2 0
#endif
#include <deep_gemm/scheduler/sm89_mega_moe.cuh>
#include <deep_gemm/impls/int8_gemm_cutlass3.cuh>
#include <deep_gemm/epilogue/mega_moe_l2_epilogue.cuh>
#include <deep_gemm/layout/routed_moe.cuh>

namespace deep_gemm {

template <
    class ProblemShape_,
    class CollectiveMainloop_,
    class CollectiveEpilogue_,
    class TileScheduler_,
    bool kEnableSboOverlap, class ScatterEpilogue, bool UsePaddedValidRows, class TailFamily>
class ChannelwiseFp8DeepGemmScatterUniversal
    : public cutlass::gemm::kernel::DeepGemmUniversal<
          ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, kEnableSboOverlap> {
public:
  using BaseUniversal = cutlass::gemm::kernel::DeepGemmUniversal<
      ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, kEnableSboOverlap>;
  // The base owns the ordinary GEMM types, parameter ABI and launch geometry.
  // This adapter adds routed stores and replica operands to that contract.
  using typename BaseUniversal::ProblemShape;
  using typename BaseUniversal::CollectiveMainloop;
  using typename BaseUniversal::TileShape;
  using typename BaseUniversal::TiledMma;
  using typename BaseUniversal::ElementA;
  using typename BaseUniversal::StrideA;
  using typename BaseUniversal::ElementB;
  using typename BaseUniversal::StrideB;
  using typename BaseUniversal::ElementAccumulator;
  using typename BaseUniversal::MainloopArguments;
  using typename BaseUniversal::MainloopParams;
  using typename BaseUniversal::CollectiveEpilogue;
  using typename BaseUniversal::ElementC;
  using typename BaseUniversal::StrideC;
  using typename BaseUniversal::ElementD;
  using typename BaseUniversal::StrideD;
  using typename BaseUniversal::ElementCompute;
  using typename BaseUniversal::EpilogueArguments;
  using typename BaseUniversal::EpilogueParams;
  using typename BaseUniversal::TileScheduler;
  using typename BaseUniversal::TileSchedulerArguments;
  using typename BaseUniversal::TileSchedulerParams;
  using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;
  using BaseUniversal::MaxThreadsPerBlock;
  using BaseUniversal::MinBlocksPerMultiprocessor;
  using BaseUniversal::NumMmaWarpGroups;
  using BaseUniversal::N;
  using BaseUniversal::K;
  static constexpr uint32_t NPrefetchCachelines = BaseUniversal::N_PREFETCH_CACHELINE;

  static constexpr uint32_t BlockM =
      CUTE_STATIC_V(cute::size<0>(TileShape{}));
  static constexpr uint32_t BlockN =
      CUTE_STATIC_V(cute::size<1>(TileShape{}));
  static_assert(TileScheduler::GEMM_TYPE == GemmType::MGroupedNoPad);
  union SharedStorage {
    typename CollectiveMainloop::SharedStorage mainloop;
    typename ScatterEpilogue::SharedStorage scatter;
  };
  static constexpr int SharedStorageSize = sizeof(SharedStorage);

  struct Arguments : BaseUniversal::Arguments {
    layout::ChannelwiseScatterParams scatter{};
    ElementB const* rhs_replicas{nullptr};
    float const* rhs_replica_scales{nullptr};
    uint32_t num_master_groups{TileScheduler::kNumGroups};
    const int32_t* src_m_offsets{nullptr};
  };

  struct Params : BaseUniversal::Params {
    layout::ChannelwiseScatterParams scatter{};
    ElementB const* rhs_replicas{nullptr};
    float const* rhs_replica_scales{nullptr};
    uint32_t num_master_groups{TileScheduler::kNumGroups};
    const int32_t* src_m_offsets{nullptr};
  };

  static Params to_underlying_arguments(
      Arguments const& args, void* workspace) {
    return {
        BaseUniversal::to_underlying_arguments(args, workspace),
        args.scatter,
        args.rhs_replicas,
        args.rhs_replica_scales,
        args.num_master_groups,
        args.src_m_offsets};
  }

  static bool can_implement(Arguments const& args) {
    return args.mode == GemmUniversalMode::kGemm;
  }

  using BaseUniversal::get_workspace_size;
  using BaseUniversal::initialize_workspace;
  using BaseUniversal::get_grid_shape;
  using BaseUniversal::get_block_shape;

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf, const layout::SymBuffer<>& scatter_buffer) {
    using namespace cute;

    const int warp_idx = cutlass::canonical_warp_idx_sync();
    using MainStorage=typename CollectiveMainloop::SharedStorage;
    using MainBLayout=typename CollectiveMainloop::SmemLayoutB;
    constexpr int beginB=offsetof(MainStorage,smem_b);
    constexpr int strideB=BlockN*cute::size<2>(TileShape{})*sizeof(ElementB);
    constexpr int epiSize=sizeof(typename ScatterEpilogue::SharedStorage);
#if defined(MM_RETIRE_ONLY) && MM_RETIRE_ONLY
    constexpr bool decodeHandoff=N==6144 && K==3072 && TileScheduler::kNumGroups==16 &&
        !TileScheduler::kIsNoPadPreprocessLayout && BlockM<256;
#else
    constexpr bool decodeHandoff=false;
#endif
    constexpr int stages=CollectiveMainloop::DispatchPolicy::Stages;
    constexpr bool separateEpi=decodeHandoff && BlockM==64 && sizeof(MainStorage)+epiSize<=248*1024;
    // The current scatter and the next tile share the arena. Reserve room for
    // scatter before choosing how many B stages fit (at most two for BM32).
    // When A is seeded too, place scatter after the live B stages or in its
    // own storage. With B alone, scatter can reuse the unused A prefix if it fits.
    constexpr int desired=BlockM==32?2:stages;
    constexpr int seedA=decodeHandoff && BlockM<=64?stages:0;
    constexpr int available=separateEpi || (!seedA && beginB>=epiSize)
        ? desired : (SharedStorageSize-beginB-epiSize)/strideB;
    constexpr int seedCount=decodeHandoff && available>0 ? (available<desired?available:desired):0;
    constexpr int epiOffset=seedCount && !separateEpi && (seedA || beginB<epiSize)?
        beginB+seedCount*strideB:0;
    static_assert(epiOffset+epiSize<=SharedStorageSize);
    static_assert(!seedCount || MainBLayout{}(0,0,1)*sizeof(ElementB)==strideB);
    char* scatterShared=smem_buf+epiOffset;
    if constexpr (separateEpi) {
      __shared__ typename ScatterEpilogue::SharedStorage scatterStorage;
      scatterShared=reinterpret_cast<char*>(&scatterStorage);
    }
    bool seededNext=false;
    if constexpr (TileScheduler::GEMM_TYPE == GemmType::MGroupedNoPad) {
      if (warp_idx < static_cast<int>(NPrefetchCachelines)) {
        __ppu_prefetch_KSD(
            static_cast<void*>(
                const_cast<int32_t*>(
                    params.scheduler.grouped_layout +
                    (warp_idx << 5))));
      }
    }


#if defined(MM_LOCAL_TAIL_QUEUE) && MM_LOCAL_TAIL_QUEUE
    // Bound the persistent loop by the grouped M tiles. The preprocessed
    // scheduler already carries this bound and checks it in fetch_next_work.
    uint32_t m_tiles = 0;
    if constexpr (!TileScheduler::kIsNoPadPreprocessLayout) {
      const uint32_t lane = threadIdx.x % 32;
      for (uint32_t e = lane; e < TileScheduler::kNumGroups; e += 32)
        m_tiles += math::ceil_div(
            static_cast<uint32_t>(__ldg(params.scheduler.grouped_layout + e)),
            uint32_t(BlockM));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        m_tiles += __shfl_xor_sync(0xffffffffu, m_tiles, off);
    }
    const uint32_t work_tiles = m_tiles * math::ceil_div(N, BlockN);
    TileScheduler scheduler(params.scheduler);
    SharedStorage& shared_storage =
        *reinterpret_cast<SharedStorage*>(smem_buf);
    const int thread_idx = static_cast<int>(threadIdx.x);
    auto block_shape = TileShape{};

    uint32_t m_block_idx;
    uint32_t n_block_idx;
    constexpr bool balance=UsePaddedValidRows && BlockM==256 && N==6144 && K==3072 && TileScheduler::kNumGroups==16 && !TileScheduler::kIsNoPadPreprocessLayout;
    constexpr unsigned last_experts=6;
    const unsigned l=threadIdx.x%32;
    const unsigned cols=TileScheduler::kNumNBlocks;
    unsigned count=0, real=0, nblocks=0, nheavy=0, hprefix=0;
    unsigned static_end=work_tiles;
    if constexpr(balance) {
        if(l<last_experts) {
            unsigned ex=16-last_experts+l;
            count=__ldg(params.scheduler.grouped_layout+ex);
            if constexpr(UsePaddedValidRows) real=__ldg(params.scatter.valid_rows+ex);
            else real=count;
            nblocks=math::ceil_div(count,unsigned(BlockM));
            nheavy=nblocks-unsigned(nblocks && real>(nblocks-1)*BlockM && real-(nblocks-1)*BlockM<=64);
        }
        hprefix=nheavy;unsigned total=nblocks;
        #pragma unroll
        for(int o=1;o<last_experts;o*=2) {
            unsigned hp=__shfl_up_sync(0xffffffffu,hprefix,o), tp=__shfl_up_sync(0xffffffffu,total,o);
            if(l>=o){hprefix+=hp;total+=tp;}
        }
        static_end-=__shfl_sync(0xffffffffu,total,last_experts-1)*cols;
    }
    const unsigned last_waves=(work_tiles/gridDim.x>3?(work_tiles/gridDim.x-3)*gridDim.x:0);
    const unsigned dynamic_start=static_end>last_waves?static_end:last_waves;
    unsigned next=blockIdx.x;
    #pragma clang loop licm(disable)
    while (true) {
      bool has_work;
      if constexpr(balance) {
        unsigned ticket=next;
        if(ticket>=dynamic_start && dynamic_start<work_tiles) {
            const auto pool=layout::get_num_max_pool_tokens(8u,unsigned(params.scatter.token_capacity),4u,16u);
            auto* counter=reinterpret_cast<uint32_t*>(const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(params.scatter.src_info))+pool);
            auto* shared_ticket=reinterpret_cast<volatile unsigned*>(smem_buf);
            if(thread_idx==0) *shared_ticket=dynamic_start+atomicAdd(counter,1u);
            __ppu_barrier_sync_nocnt(0,1);
            ticket=*shared_ticket;
            __ppu_barrier_sync_nocnt(0,1);
        }
        if(ticket>=work_tiles)break;
        next+=gridDim.x;
        if(ticket<static_end) has_work=sched::fetch_scatter_work<1>(scheduler,ticket,m_block_idx,n_block_idx);
        else {
            unsigned rest=ticket-static_end, m=rest/cols;
            n_block_idx=rest%cols;
            unsigned full=__shfl_sync(0xffffffffu,hprefix,last_experts-1);
            unsigned e;
            if(m<full) {
                e=__popc(__ballot_sync(0xffffffffu,l<last_experts && hprefix<=m));
                m_block_idx=m-__shfl_sync(0xffffffffu,hprefix-nheavy,e);
            } else {
                unsigned mask=__ballot_sync(0xffffffffu,l<last_experts && nheavy<nblocks);
                unsigned idx=m-full;
                for(unsigned j=0;j<idx;++j)mask&=mask-1;
                e=__ffs(mask)-1;
                m_block_idx=__shfl_sync(0xffffffffu,nheavy,e);
            }
            scheduler.curr_group_idx=16-last_experts+e;
            scheduler.curr_group_m=__shfl_sync(0xffffffffu,count,e);
            scheduler.curr_cumsum_m=__ldg(params.src_m_offsets+scheduler.curr_group_idx);
            has_work=true;
        }
      } else {
        if(!TileScheduler::kIsNoPadPreprocessLayout && scheduler.current_iter*gridDim.x+blockIdx.x>=work_tiles) break;
        has_work=scheduler.fetch_next_work(m_block_idx,n_block_idx);
      }

      if (!has_work) {
        break;
      }
      if constexpr (UsePaddedValidRows && !TileScheduler::kIsNoPadPreprocessLayout) {
        scheduler.curr_cumsum_m = __ldg(params.src_m_offsets + scheduler.curr_group_idx);
      }

#else
    // Bound the persistent loop by the grouped M tiles. The preprocessed
    // scheduler already carries this bound and checks it in fetch_next_work.
    constexpr bool smallGroups=TileScheduler::kNumGroups==16 && N==6144 && K==3072 && !TileScheduler::kIsNoPadPreprocessLayout;
    const unsigned lane=threadIdx.x&31;
    unsigned rows=0,valid_rows=0,physical=0,end=0,m_tiles=0;
    if constexpr(smallGroups) {
        if(lane<16) {
            rows=__ldg(params.scheduler.grouped_layout+lane);
            if constexpr(UsePaddedValidRows) {
                valid_rows=__ldg(params.scatter.valid_rows+lane);
                physical=__ldg(params.src_m_offsets+lane);
            } else valid_rows=rows;
        }
        end=math::ceil_div(rows,unsigned(BlockM));
        unsigned row_end=rows;
        #pragma unroll
        for(int k=1;k<16;k*=2) {
            unsigned b=__shfl_up_sync(0xffffffffu,end,k);
            if(lane>=k) end+=b;
            if constexpr(!UsePaddedValidRows) {
                b=__shfl_up_sync(0xffffffffu,row_end,k);
                if(lane>=k) row_end+=b;
            }
        }
        if constexpr(!UsePaddedValidRows) physical=row_end-rows;
        m_tiles=__shfl_sync(0xffffffffu,end,15);
    } else if constexpr (!TileScheduler::kIsNoPadPreprocessLayout) {
      const uint32_t lane = threadIdx.x % 32;
      for (uint32_t e = lane; e < TileScheduler::kNumGroups; e += 32)
        m_tiles += math::ceil_div(
            static_cast<uint32_t>(__ldg(params.scheduler.grouped_layout + e)),
            uint32_t(BlockM));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        m_tiles += __shfl_xor_sync(0xffffffffu, m_tiles, off);
    }
    const uint32_t work_tiles = m_tiles * math::ceil_div(N, BlockN);
    TileScheduler scheduler(params.scheduler);
    SharedStorage& shared_storage =
        *reinterpret_cast<SharedStorage*>(smem_buf);
    const int thread_idx = static_cast<int>(threadIdx.x);
    auto block_shape = TileShape{};

    uint32_t m_block_idx;
    uint32_t n_block_idx;
    #pragma clang loop licm(disable)
    while (TileScheduler::kIsNoPadPreprocessLayout ||
           scheduler.current_iter * gridDim.x + blockIdx.x < work_tiles) {
      bool has_work=true;
      unsigned cursor_valid=0;
      if constexpr(smallGroups) {
          const unsigned work=(scheduler.current_iter++)*gridDim.x+blockIdx.x;
          constexpr unsigned cols=TileScheduler::kNumNBlocks;
          unsigned mb=work/cols;
          unsigned e=__popc(__ballot_sync(0xffffffffu,lane<16 && end<=mb));
          unsigned group_end=__shfl_sync(0xffffffffu,end,e);
          unsigned length=__shfl_sync(0xffffffffu,rows,e);
          unsigned blocks=math::ceil_div(length,unsigned(BlockM));
          unsigned begin=group_end-blocks;
          scheduler.curr_group_idx=e;scheduler.curr_group_m=length;scheduler.curr_cumsum=begin;
          scheduler.curr_cumsum_m=__shfl_sync(0xffffffffu,physical,e);
          cursor_valid=__shfl_sync(0xffffffffu,valid_rows,e);
          scheduler.get_swizzled_block_idx(blocks,work-begin*cols,m_block_idx,n_block_idx);
      } else {
          has_work=scheduler.fetch_next_work(m_block_idx,n_block_idx);
      }

      if (!has_work) {
        break;
      }
      if constexpr (UsePaddedValidRows && !TileScheduler::kIsNoPadPreprocessLayout && !smallGroups) {
        scheduler.curr_cumsum_m = __ldg(params.src_m_offsets + scheduler.curr_group_idx);
      }

#endif
      const bool seededCurrent=seededNext;
      seededNext=false;
      const uint32_t row_start = m_block_idx * BlockM;
      uint32_t problem_m = scheduler.curr_problem_m();
      if constexpr (UsePaddedValidRows) {
#if defined(MM_LOCAL_TAIL_QUEUE) && MM_LOCAL_TAIL_QUEUE
        const int valid = __ldg(params.scatter.valid_rows + scheduler.curr_group_idx);
#else
        const int valid = smallGroups ? int(cursor_valid) : __ldg(params.scatter.valid_rows + scheduler.curr_group_idx);
#endif
        if (valid <= 0 || row_start >= static_cast<uint32_t>(valid)) continue;
        problem_m = cute::min(problem_m, static_cast<uint32_t>(valid));
        if (row_start >= problem_m) continue;
      }


#if defined(MM_RETIRE_ONLY) && MM_RETIRE_ONLY
      constexpr bool decodeHandoffProtocol=true;
#else
      constexpr bool decodeHandoffProtocol=false;
#endif
      constexpr unsigned warpCount=cute::size(TiledMma{})/32;
      constexpr bool cacheRoutes=decodeHandoffProtocol && N==6144 && K==3072 && TileScheduler::kNumGroups==16 &&
             !TileScheduler::kIsNoPadPreprocessLayout && BlockM<=32*warpCount;
      const uint32_t firstRoute=scheduler.curr_offset_m()+row_start;
      auto readRoute=[&]()->uint64_t {
           const unsigned row=thread_idx/32+(thread_idx%32)*warpCount;
           if(row>=BlockM || row_start+row>=problem_m) return 0;
           return __ldg(reinterpret_cast<const uint64_t*>(params.scatter.src_info)+firstRoute+row);
      };
      uint64_t cachedRoute=0;
      if constexpr(cacheRoutes) cachedRoute=readRoute();
      if constexpr(N==6144 && K==3072 && TileScheduler::kNumGroups==16 && BlockM==256 && BlockN==256 && cute::size(TiledMma{})==512) {
        static_assert(cute::size(typename TailFamily::TiledMma{})==512);
        static_assert(sizeof(typename TailFamily::CollectiveMainloop::SharedStorage)<=SharedStorageSize);
        constexpr unsigned compact_m=cute::size<0>(typename TailFamily::TileShape{});
        if(problem_m-row_start<=compact_m) {
      constexpr uint32_t L = 1;
      auto problem_shape_mnkl =
          ProblemShape{problem_m, N, K, L};
      auto block_coord_mnkl =
          make_coord(m_block_idx*(BlockM/compact_m), n_block_idx, _, 0);

      typename TailFamily::TiledMma tiled_mma;
      typename TailFamily::TileShape block_shape;
      auto accumulators = make_fragment_like<ElementCompute>(
          partition_fragment_C(tiled_mma, take<0, 2>(block_shape)));
      clear(accumulators);
      auto residue_mnk =
          make_tuple(uint32_t{0}, uint32_t{0}, uint32_t{0});

      // Keep all prologue/mainloop-only objects out of the epilogue live
      // range.  BM256/S4 is at the PPU0015 register ceiling, so retaining
      // offsets, operand pointers, load tensors, and the K iterator across
      // staged scatter causes otherwise avoidable private spills.
      {
        const int offset_m =
            static_cast<int>(scheduler.curr_offset_m());
        const int64_t offset_a = scheduler.curr_offset_a();
        const uint32_t expert_id = scheduler.curr_group_idx;
        const bool use_replica =
            params.rhs_replicas != nullptr &&
            expert_id >= params.num_master_groups;
        const uint32_t rhs_group = use_replica
            ? expert_id - params.num_master_groups
            : expert_id;
        const int64_t offset_b = use_replica
            ? static_cast<int64_t>(rhs_group) * N * K
            : scheduler.curr_offset_b(m_block_idx);
        using TailMainloop=typename TailFamily::CollectiveMainloop;
        const auto& source=params.mainloop;
        typename TailMainloop::Params mainloop_params{source.ptr_A,source.dA,source.ptr_B,source.dB,source.ptr_scale_A,source.ptr_scale_B};
        if (use_replica) {
          mainloop_params.ptr_B = params.rhs_replicas;
          mainloop_params.ptr_scale_B = params.rhs_replica_scales;
        }
        const ElementA* ptr_a =
            reinterpret_cast<const ElementA*>(
                mainloop_params.ptr_A) +
            offset_a;
        const ElementB* ptr_b =
            reinterpret_cast<const ElementB*>(
                mainloop_params.ptr_B) +
            offset_b;

        const auto tile_residue = deep_gemm::compute_channelwise_tile<TailMainloop, N, false, 0, false, (MM_FP8_PACKED_L2 ? 256 : 0), 256>(
            problem_shape_mnkl, block_coord_mnkl, mainloop_params, problem_m,
            offset_m, offset_b, ptr_a, ptr_b, accumulators,
            thread_idx, warp_idx, smem_buf);
        residue_mnk = make_tuple(
            static_cast<uint32_t>(get<0>(tile_residue)),
            static_cast<uint32_t>(get<1>(tile_residue)),
            static_cast<uint32_t>(get<2>(tile_residue)));
      }

      using TailEpi=typename TailFamily::ScatterEpilogue;
      typename TailEpi::Params scatter{};
      scatter.src_info = params.scatter.src_info;
      scatter.token_capacity = params.scatter.token_capacity;
      TailEpi epilogue(scatter,*reinterpret_cast<typename TailEpi::SharedStorage*>(smem_buf));
      if constexpr(cacheRoutes) epilogue.use_warp_routes(cachedRoute,firstRoute);
      epilogue(problem_shape_mnkl, block_shape, block_coord_mnkl, accumulators,
               tiled_mma, residue_mnk, thread_idx, smem_buf, scheduler.curr_group_idx,
               scheduler.curr_cumsum_m, scatter_buffer);
          continue;
        }
      }
      constexpr uint32_t L = 1;
      auto problem_shape_mnkl =
          ProblemShape{problem_m, N, K, L};
      auto block_coord_mnkl =
          make_coord(m_block_idx, n_block_idx, _, 0);

      TiledMma tiled_mma;
      auto accumulators = make_fragment_like<ElementCompute>(
          partition_fragment_C(tiled_mma, take<0, 2>(block_shape)));
      clear(accumulators);
      auto residue_mnk =
          make_tuple(uint32_t{0}, uint32_t{0}, uint32_t{0});

      // Keep all prologue/mainloop-only objects out of the epilogue live
      // range.  BM256/S4 is at the PPU0015 register ceiling, so retaining
      // offsets, operand pointers, load tensors, and the K iterator across
      // staged scatter causes otherwise avoidable private spills.
      {
        const int offset_m =
            static_cast<int>(scheduler.curr_offset_m());
        const int64_t offset_a = scheduler.curr_offset_a();
        const uint32_t expert_id = scheduler.curr_group_idx;
        const bool use_replica =
            params.rhs_replicas != nullptr &&
            expert_id >= params.num_master_groups;
        const uint32_t rhs_group = use_replica
            ? expert_id - params.num_master_groups
            : expert_id;
        const int64_t offset_b = use_replica
            ? static_cast<int64_t>(rhs_group) * N * K
            : scheduler.curr_offset_b(m_block_idx);
        auto mainloop_params = params.mainloop;
        if (use_replica) {
          mainloop_params.ptr_B = params.rhs_replicas;
          mainloop_params.ptr_scale_B = params.rhs_replica_scales;
        }
        const ElementA* ptr_a =
            reinterpret_cast<const ElementA*>(
                mainloop_params.ptr_A) +
            offset_a;
        const ElementB* ptr_b =
            reinterpret_cast<const ElementB*>(
                mainloop_params.ptr_B) +
            offset_b;

        const auto tile_residue = deep_gemm::compute_channelwise_tile<CollectiveMainloop, N, false,
            (BlockM==32 && BlockN==128 && K==3072 && N==6144 ? K : 0),
            (N==6144 && K==3072 && BlockN==256 && (BlockM==64 || BlockM==128)), (MM_FP8_PACKED_L2 ? 256 : 0), 256, seedCount, seedA>(
            problem_shape_mnkl, block_coord_mnkl, mainloop_params, problem_m,
            offset_m, offset_b, ptr_a, ptr_b, accumulators,
            thread_idx, warp_idx, smem_buf,seededCurrent);
        residue_mnk = make_tuple(
            static_cast<uint32_t>(get<0>(tile_residue)),
            static_cast<uint32_t>(get<1>(tile_residue)),
            static_cast<uint32_t>(get<2>(tile_residue)));
      }

#if !defined(MM_LOCAL_TAIL_QUEUE) || !MM_LOCAL_TAIL_QUEUE
      if constexpr(seedCount>0) {
        // The persistent grid gives this CTA a predictable successor. Reuse the
        // scheduler's expert boundaries and swizzle so the copies target exactly
        // the tile fetched next. A dynamic tail queue cannot make that guarantee.
        // Issue copies before scatter to overlap the next prologue with this
        // tile's stores. No successor or no live rows leaves the normal prologue.
        const unsigned next=scheduler.current_iter*gridDim.x+blockIdx.x;
        if(next<work_tiles) {
          constexpr unsigned cols=TileScheduler::kNumNBlocks;
          const unsigned ex=__popc(__ballot_sync(0xffffffffu,lane<16 && end<=next/cols));
          const unsigned blocks=math::ceil_div(__shfl_sync(0xffffffffu,rows,ex),unsigned(BlockM));
          const unsigned base=__shfl_sync(0xffffffffu,end,ex)-blocks;
          unsigned rm,cn;
          scheduler.get_swizzled_block_idx(blocks,next-base*cols,rm,cn);
          const unsigned active=__shfl_sync(0xffffffffu,valid_rows,ex);
          if(rm*BlockM<active && (BlockM<256 || active-rm*BlockM>64)) {
            const bool replica=ex>=params.num_master_groups && params.rhs_replicas;
            const ElementB* weights=(replica?params.rhs_replicas:params.mainloop.ptr_B)+
                int64_t(replica?ex-params.num_master_groups:ex)*N*K;
            CollectiveMainloop loop(params.mainloop,make_shape(int(active),N,K));
            if constexpr(MM_FP8_PACKED_L2) {
              constexpr int pn=256,pk=256;
              using BT=typename CollectiveMainloop::GmemTiledCopyB::Tiler_MN;
              auto stride=params.mainloop.dB;
              get<0>(stride)=pk;
              const int start=(cn*BlockN/pn)*pn;
              weights+=int64_t(start)*(K-pk);
              loop.gmem_tiled_copy_B.desc_.template init<ElementB,false,get<0>(BT{}),get<1>(BT{})>(
                  nullptr,N,pk,stride);
            }
            auto source=make_tensor(make_gmem_ptr(weights),make_shape(N,K,1),params.mainloop.dB);
            auto matrix=make_mix_tensor_like(source(_,_,0));
            auto gb=local_tile(matrix,TileShape{},make_coord(0,cn,_),Step<X,_1,_1>{});
            auto sb=make_tensor(make_smem_ptr(reinterpret_cast<MainStorage*>(smem_buf)->smem_b.data()),MainBLayout{});
            auto thr=loop.gmem_tiled_copy_B.get_slice(thread_idx);
            auto src=thr.partition_S(gb);
            auto dst=thr.partition_D(sb);
            const uint32_t row_base=__shfl_sync(0xffffffffu,physical,ex);
            if(warp_idx==0) {
              auto a=params.mainloop.ptr_A+int64_t(row_base)*K;
              auto source_a=make_tensor(make_gmem_ptr(a),make_shape(int(active),K,1),params.mainloop.dA);
              auto matrix_a=make_mix_tensor_like(source_a(_,_,0));
              auto ga=local_tile(matrix_a,TileShape{},make_coord(rm,cn,_),Step<_1,X,_1>{});
              auto sa=make_tensor(make_smem_ptr(reinterpret_cast<MainStorage*>(smem_buf)->smem_a.data()),typename CollectiveMainloop::SmemLayoutA{});
              auto thr=loop.gmem_tiled_copy_A.get_slice(thread_idx);
              auto src=thr.partition_S(ga); auto dst=thr.partition_D(sa);
              CUTLASS_PRAGMA_UNROLL
              for(int k=0;k<seedA;++k)
                copy(loop.gmem_tiled_copy_A,src(_,_,_,k),dst(_,_,_,k));
            }
            if(warp_idx==(CollectiveMainloop::SplitAIU?1:0)) {
              CUTLASS_PRAGMA_UNROLL
              for(int k=0;k<seedCount;++k)
                if constexpr(MM_FP8_PACKED_L2) {
                  constexpr int bk=cute::size<2>(TileShape{}), n_per=256/bk;
                  auto tile=src(_,_,_,0);
                  tile.data().ptr_=tile.data().ptr_+(k/n_per)*(256*256)+(k%n_per)*bk;
                  copy(loop.gmem_tiled_copy_B,tile,dst(_,_,_,k));
                } else copy(loop.gmem_tiled_copy_B,src(_,_,_,k),dst(_,_,_,k));
            }
            cp_async_fence();
            // The fence commits the copies. This flag means issued, not ready:
            // the next mainloop still waits before reading shared memory.
            seededNext=true;
          }
        }
      }
#endif
      typename ScatterEpilogue::Params scatter{};
      scatter.src_info = params.scatter.src_info;
      scatter.token_capacity = params.scatter.token_capacity;
      ScatterEpilogue epilogue(scatter,*reinterpret_cast<typename ScatterEpilogue::SharedStorage*>(scatterShared));
      if constexpr(cacheRoutes) epilogue.use_warp_routes(cachedRoute,firstRoute);
      epilogue(problem_shape_mnkl, block_shape, block_coord_mnkl, accumulators,
               tiled_mma, residue_mnk, thread_idx, scatterShared, scheduler.curr_group_idx,
               scheduler.curr_cumsum_m, scatter_buffer);
    }
    __ppu_wait_remote_vstcnt(0);
    __ppu_wait_vstcnt(0);
  }
};

template <
    typename ElementAB, typename ElementAcc,
    uint32_t ShapeN, uint32_t ShapeK,
    uint32_t BlockM, uint32_t BlockN, uint32_t BlockK,
    uint32_t WarpM, uint32_t WarpN,
    uint32_t NumGroups, uint32_t NumStages,
    GemmType GemmTypeValue,
    bool EnableSboOverlap = false,
    KernelStrategy KernelStrategyValue = KernelStrategy::Default,
    bool UsePaddedValidRows = true, uint32_t NumRanks = 1>
class ChannelwiseFp8GemmWithScatter {
public:

  static_assert(KernelStrategyValue == KernelStrategy::Default,
                "channelwise fused scatter supports Default only");
  static_assert(
      cute::is_same_v<ElementAB, cutlass::float_e4m3_t>,
      "channelwise FP8 scatter requires E4M3 inputs");
  static_assert(
      cute::is_same_v<ElementAcc, float>,
      "channelwise FP8 scatter requires FP32 accumulators");
  static_assert(
      BlockN == 128 || BlockN == 256,
      "channelwise BF16 scatter supports 128- or 256-column tiles");
  static_assert(
      ShapeN % BlockN == 0,
      "channelwise BF16 scatter requires ShapeN to be divisible by "
      "BlockN so every full-warp store remains in bounds");

    using ElementA = ElementAB;
    using ElementB = ElementAB;
    using ElementC = cutlass::bfloat16_t;
    using ElementD = ElementC;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;
    using ElementCompute = float;
    using ArchTag = cutlass::arch::PPU0015;

    using TileShape =
        Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
    static constexpr int WarpOnM = BlockM / WarpM;
    static constexpr int WarpOnN = BlockN / WarpN;
    using MmaInst = typename cutlass::gemm::config::GetAiuMmaInst<
        ArchTag, ElementAB, ElementAB, ElementAcc>::type;
    using TiledMma = TiledMMA<
        MMA_Atom<MmaInst>,
        Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>,
        Tile<Int<WarpOnM * 16>, Int<WarpOnN * 16>, _32>>;

    static constexpr bool TransA = false;
    static constexpr bool TransB = false;
    static constexpr int SmemLayoutStageStrideA = BlockM * BlockK;
    static constexpr int SmemLayoutStageStrideB = BlockN * BlockK;
    using DefaultOperandA =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<
            ArchTag, ElementA, TransA, Int<BlockM>, Int<BlockK>,
            false, SmemLayoutStageStrideA>;
    using DefaultOperandB =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<
            ArchTag, ElementB, TransB, Int<BlockN>, Int<BlockK>,
            true, SmemLayoutStageStrideB>;
    using SmemLayoutAtomA = typename DefaultOperandA::SmemLayoutAtom;
    using SmemCopyAtomA = typename DefaultOperandA::SmemCopyAtom;
    using GmemTiledCopyA = typename DefaultOperandA::GmemTiledCopy;
    using SmemLayoutAtomB = typename DefaultOperandB::SmemLayoutAtom;
    using SmemCopyAtomB = typename DefaultOperandB::SmemCopyAtom;
    using GmemTiledCopyB = typename DefaultOperandB::GmemTiledCopy;

    using KernelSchedule = cutlass::gemm::KernelAiuMultistage;
    using DispatchPolicy = cutlass::gemm::MainloopPPUAiuA8W8<NumStages, KernelSchedule>;
    using CollectiveMainloop =
        cutlass::gemm::collective::CollectiveMma<
            ArchTag, DispatchPolicy, TileShape,
            ElementA, cutlass::detail::TagToStrideA_t<LayoutA>,
            ElementB, cutlass::detail::TagToStrideB_t<LayoutB>,
            TiledMma,
            GmemTiledCopyA, SmemLayoutAtomA, SmemCopyAtomA,
            cute::identity,
            GmemTiledCopyB, SmemLayoutAtomB, SmemCopyAtomB,
            cute::identity>;

    static constexpr bool IsAlignedN = ShapeN % BlockN == 0;
    using BaseCollectiveEpilogue =
        cutlass::epilogue::collective::DefaultEpilogueNoTsm<
            cutlass::detail::TagToStrideA_t<LayoutC>,
            cutlass::detail::TagToStrideA_t<LayoutD>,
            cutlass::epilogue::thread::LinearCombination<
                ElementC, 2, float, float,
                cutlass::epilogue::thread::ScaleType::Nothing>,
            cutlass::gemm::EpilogueDefault,
            IsAlignedN>;

    using TileScheduler = cute::conditional_t<GemmTypeValue == GemmType::MGroupedNoPad,
        sched::RoutedMegaMoEScheduler<ShapeN, ShapeK, BlockM, BlockN, NumGroups, NumRanks>,
        DeepGemmScheduler<GemmTypeValue, ShapeN, ShapeK, BlockM, BlockN, NumGroups>>;
    using ScatterEpilogue = epilogue::MegaMoEScatterEpilogue<
        cutlass::detail::TagToStrideC_t<LayoutC>, cutlass::detail::TagToStrideC_t<LayoutD>,
        Layout<Shape<Int<(BlockM / WarpM) * 16>, Int<BlockN>>, Stride<Int<BlockN>, _1>>,
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>, ElementAcc, ElementD,
        cutlass::epilogue::thread::LinearCombination<ElementD, 16, float, float>,
        layout::kNumMaxRanks, true, false, false, true, true>;
#if defined(MM_RETIRE_ONLY) && MM_RETIRE_ONLY
    static constexpr int compact_m=128;
#else
    static constexpr int compact_m=64;
#endif
    using TailFamily=ChannelwiseFp8GemmWithScatter<ElementAB,ElementAcc,ShapeN,ShapeK,compact_m,BlockN,BlockK,
        compact_m/4,64,NumGroups,NumStages,GemmTypeValue,EnableSboOverlap,KernelStrategyValue,UsePaddedValidRows,NumRanks>;
    using DefaultGemmKernel = ChannelwiseFp8DeepGemmScatterUniversal<
        Shape<int, int, int, int>, CollectiveMainloop, BaseCollectiveEpilogue, TileScheduler,
        EnableSboOverlap, ScatterEpilogue, UsePaddedValidRows,TailFamily>;
    using GemmKernel = DefaultGemmKernel;

    using StrideA = typename GemmKernel::StrideA;
    using StrideB = typename GemmKernel::StrideB;
    using StrideD = typename GemmKernel::StrideD;

};

}  // namespace deep_gemm
