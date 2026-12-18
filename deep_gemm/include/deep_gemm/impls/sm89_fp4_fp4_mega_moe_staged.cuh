#pragma once
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright tirx-for-flashmla authors
// Modified for DeepGEMM-for-sail: prequantized dispatch input, completion
// generation update, and fused BF16 shared-expert add in the reduce kernel.
// Staged L1 (prequantized input) + L2 + reduce kernels.
#include <accutlass.hpp>
#include <cstdint>
#include <hggc.h>
#include <hggc_bf16.h>
#include <hggc_runtime.h>
#include <deep_gemm/common/api_builtin.cuh>

#ifdef MEGA_MOE_STAGED_DEFINE_L1
extern "C" __global__ __launch_bounds__(512, 1) void mega_moe_staged_l1_kernel(
    const unsigned long long* peer_bases_ptr,
    const unsigned char* x_fp4_ptr,
    const unsigned char* x_sf_ptr,
    const long long* ids_ptr,
    int* recv_stats_ptr,
    unsigned int* copy_ready_ptr,
    unsigned int* tasks_l1_ptr,
    unsigned int* tasks_l2_ptr,
    unsigned int* src_info_ptr,
    unsigned char* l1acts_ptr,
    unsigned short* l1sf_ptr,
    const unsigned char* w1_ptr,
    const unsigned short* w1sf_ptr,
    unsigned char* l2acts_ptr,
    unsigned short* l2sf_ptr,
    const unsigned char* w2_ptr,
    const unsigned short* w2sf_ptr,
    int num_tokens, int raw_stride, int has_recv_stats,
    int my_rank, long long off_staging_cnt, long long off_staging_tok,
    long long off_staging_sf, long long off_dispatch, long long off_scatter,
    int push_disp, unsigned int* dg_arrival_ptr) {
  extern __shared__ char smem_storage[];
  void* smem_ptr = smem_storage;
  constexpr int hidden = MEGA_MOE_STAGED_HIDDEN;
  constexpr int inter = MEGA_MOE_STAGED_INTER;
  constexpr int num_experts = MEGA_MOE_STAGED_NUM_EXPERTS;
  constexpr int topk = MEGA_MOE_STAGED_TOPK;
  constexpr int ep_size = MEGA_MOE_STAGED_EP_SIZE;
  constexpr int num_ctas = MEGA_MOE_STAGED_NUM_CTAS;
  constexpr int allow_helpers = MEGA_MOE_STAGED_ALLOW_HELPERS;
  constexpr float clamp_val = MEGA_MOE_STAGED_CLAMP_VAL;
  {

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = __ppu_read_firstlane(tid >> 5);
  const int lane = tid & 31;
  const int bdim = static_cast<int>(blockDim.x);
  const int num_warps = bdim >> 5;
  const int cta_id = static_cast<int>(blockIdx.x);
  const int num_ctas = static_cast<int>(gridDim.x);
  const int g_warp = cta_id * num_warps + warp;
  const int total_warps = num_ctas * num_warps;

  const unsigned long long* peer_bases = reinterpret_cast<const unsigned long long*>(peer_bases_ptr);
  const int warp_smem_stride = ((hidden >> 1) + (hidden >> 5) + 127) & ~127;
  unsigned long long* sPeer0 = reinterpret_cast<unsigned long long*>(
      reinterpret_cast<unsigned char*>(smem_ptr) + num_warps * warp_smem_stride);
  if (tid < ep_size) sPeer0[tid] = peer_bases[tid];
  __syncthreads();
  const unsigned long long own_base = sPeer0[my_rank];
  unsigned int* ctrl = reinterpret_cast<unsigned int*>(own_base + 0);
  unsigned long long* prof_ts = reinterpret_cast<unsigned long long*>(own_base + 64);
  if (cta_id == 0 && tid == 0) prof_ts[0] = clock64();
  const unsigned int gen = __ldbl(ctrl + 7) + 1u;
  const unsigned int parity = gen & 1u;
  unsigned int* send_cnt = reinterpret_cast<unsigned int*>(
      own_base + (parity == 0u ? 1024 : 5120));

  const unsigned char* x_fp4_in = reinterpret_cast<const unsigned char*>(x_fp4_ptr);
  const unsigned char* x_sf_in = reinterpret_cast<const unsigned char*>(x_sf_ptr);
  const long long* ids = reinterpret_cast<const long long*>(ids_ptr);
  const int H = hidden;
  const int H_half = H >> 1;
  const int H_v4 = H_half >> 4;
  const int H_sf = H >> 5;
  const int H_sf_v4 = H_sf >> 4;
  const int chunks16 = H >> 4;
  const int e_local = num_experts / ep_size;
  const long long disp_p_off = off_dispatch + static_cast<long long>(parity) * static_cast<long long>(ep_size) * raw_stride * H_half;
  const long long sf_p_off = off_staging_sf + static_cast<long long>(parity) * static_cast<long long>(ep_size) * raw_stride * H_sf;
  const long long tok_p_off = off_staging_tok + static_cast<long long>(parity) * static_cast<long long>(e_local) * ep_size * raw_stride * 4ll;
  unsigned char* local_disp = reinterpret_cast<unsigned char*>(own_base + disp_p_off + static_cast<long long>(my_rank) * raw_stride * H_half);

  unsigned char* w_fp4 = reinterpret_cast<unsigned char*>(smem_ptr) + warp * warp_smem_stride;
  unsigned char* w_sf = w_fp4 + H_half;
  const __ppu_bfloat16 k_inv6 = __float2bfloat16(0.16666667f);
  const unsigned int topk_mask = (topk == 32) ? 0xffffffffu : ((1u << topk) - 1u);


  constexpr int segments = 5;
  const bool single_wave = num_tokens <= total_warps / segments;
  if (H_v4 == 160 && num_tokens > 0 && (push_disp == 0 || single_wave)) {
    // Only segment zero may reserve the expert row. Payloads are disjoint.
    for (int index = g_warp; index < num_tokens * segments; index += total_warps) {
      const int tok = index / segments;
      const int seg = index - tok * segments;
      int my_e = -1;
      int my_owner = ep_size;
      if (lane < topk) {
        long long e = __ldg(ids + static_cast<long long>(tok) * topk + lane);
        if (e >= 0 && e < static_cast<long long>(num_experts)) {
          my_e = static_cast<int>(e);
          my_owner = my_e / e_local;
        }
      }
      unsigned int valid_mask = __ballot_sync(0xffffffffu, my_e >= 0);
      if (valid_mask != 0u) {
        int my_pos = -1;
        bool my_push_sf = false;
        unsigned int my_dup_extra = 0u;
        if (lane < topk) {
          unsigned int peers = __match_any_sync(topk_mask, my_owner);
          unsigned int same_e = __match_any_sync(topk_mask, my_e);
          my_push_sf = (my_e >= 0) && ((peers & ((1u << lane) - 1u)) == 0u);
          bool my_first_e = (my_e >= 0) && ((same_e & ((1u << lane) - 1u)) == 0u);
          if (my_first_e && seg == 0) {
            my_dup_extra = static_cast<unsigned int>(__popc(same_e) - 1);
            my_pos = static_cast<int>(atomicAdd(send_cnt + my_e, 1u));
            if (my_dup_extra != 0u) {
              __stbl(reinterpret_cast<unsigned int*>(own_base + 10092), gen);
            }
          }
        }
        unsigned int sf_mask = __ballot_sync(0xffffffffu, my_push_sf);

        __syncwarp();

        if (seg == 0 && my_pos >= 0 && my_pos < raw_stride) {
          const int le = my_e - my_owner * e_local;
          unsigned int* tok_dst = reinterpret_cast<unsigned int*>(sPeer0[my_owner] + tok_p_off);
          const long long idx = (static_cast<long long>(le) * ep_size + my_rank) * raw_stride + my_pos;
          __stbl(tok_dst + idx, (my_dup_extra << 26) | (static_cast<unsigned int>(tok) << 5) | static_cast<unsigned int>(lane));
        }

        const long long seg_sf_off = sf_p_off + (static_cast<long long>(my_rank) * raw_stride + tok) * H_sf + static_cast<long long>(seg) * 32ll;
        const long long seg_disp_off = disp_p_off + (static_cast<long long>(my_rank) * raw_stride + tok) * H_half + static_cast<long long>(seg) * 512ll;
        const int4* src_sf_v4 = reinterpret_cast<const int4*>(x_sf_in + static_cast<long long>(tok) * H_sf + static_cast<long long>(seg) * 32ll);
        const uint4* src_fp4_v4 = reinterpret_cast<const uint4*>(x_fp4_in + static_cast<long long>(tok) * H_half + static_cast<long long>(seg) * 512ll);
        const int4 sf_lane = (lane < 2) ? __ldbl(src_sf_v4 + lane) : make_int4(0, 0, 0, 0);
        const uint4 d_seg = __ldbl(src_fp4_v4 + lane);
        unsigned int m_sf = sf_mask;
        while (m_sf != 0u) {
          const int s_lane = __ffs(static_cast<int>(m_sf)) - 1;
          m_sf &= (m_sf - 1u);
          const int owner = __shfl_sync(0xffffffffu, my_owner, s_lane);
          const unsigned long long pbase = sPeer0[owner];
          if (lane < 2) {
            __stbl(reinterpret_cast<int4*>(pbase + seg_sf_off) + lane, sf_lane);
          }
          if (push_disp != 0) {
            int4* dst_d = reinterpret_cast<int4*>(pbase + seg_disp_off) + lane;
            __stbl(dst_d, *reinterpret_cast<const int4*>(&d_seg));
          }
        }
        if (push_disp == 0) {
          uint4* dst_disp = reinterpret_cast<uint4*>(local_disp + static_cast<long long>(tok) * H_half + static_cast<long long>(seg) * 512ll);
          asm volatile("ppu.st.global.bl.v4.b32 [%0], {%1, %2, %3, %4};" ::
                       "l"(dst_disp + lane), "r"(d_seg.x), "r"(d_seg.y),
                       "r"(d_seg.z), "r"(d_seg.w) : "memory");
        }
      }
      // Other lanes may reuse this warp's scale buffer for its next token.
      __syncwarp();
    }
  } else {
    for (int tok = g_warp; tok < num_tokens; tok += total_warps) {
      int my_e = -1;
      int my_owner = ep_size;
      if (lane < topk) {
        long long e = __ldg(ids + static_cast<long long>(tok) * topk + lane);
        if (e >= 0 && e < static_cast<long long>(num_experts)) {
          my_e = static_cast<int>(e);
          my_owner = my_e / e_local;
        }
      }
      unsigned int valid_mask = __ballot_sync(0xffffffffu, my_e >= 0);
      if (valid_mask == 0u) continue;
      int my_pos = -1;
      bool my_push_sf = false;
      unsigned int my_dup_extra = 0u;
      if (lane < topk) {
        unsigned int peers = __match_any_sync(topk_mask, my_owner);
        unsigned int same_e = __match_any_sync(topk_mask, my_e);
        my_push_sf = (my_e >= 0) && ((peers & ((1u << lane) - 1u)) == 0u);
        bool my_first_e = (my_e >= 0) && ((same_e & ((1u << lane) - 1u)) == 0u);
        if (my_first_e) {
          my_dup_extra = static_cast<unsigned int>(__popc(same_e) - 1);
          my_pos = static_cast<int>(atomicAdd(send_cnt + my_e, 1u));
          if (my_dup_extra != 0u) {
            __stbl(reinterpret_cast<unsigned int*>(own_base + 10092), gen);
          }
        }
      }
      unsigned int sf_mask = __ballot_sync(0xffffffffu, my_push_sf);

      __syncwarp();

      if (my_pos >= 0 && my_pos < raw_stride) {
        const int le = my_e - my_owner * e_local;
        unsigned int* tok_dst = reinterpret_cast<unsigned int*>(sPeer0[my_owner] + tok_p_off);
        const long long idx = (static_cast<long long>(le) * ep_size + my_rank) * raw_stride + my_pos;
        __stbl(tok_dst + idx, (my_dup_extra << 26) | (static_cast<unsigned int>(tok) << 5) | static_cast<unsigned int>(lane));
      }

      const long long tok_disp_off = disp_p_off + (static_cast<long long>(my_rank) * raw_stride + tok) * H_half;
      const long long tok_sf_off = sf_p_off + (static_cast<long long>(my_rank) * raw_stride + tok) * H_sf;
      const int4* src_sf_v4 = reinterpret_cast<const int4*>(x_sf_in + static_cast<long long>(tok) * H_sf);
      const uint4* src_fp4_v4 = reinterpret_cast<const uint4*>(x_fp4_in + static_cast<long long>(tok) * H_half);
      unsigned int m_sf = sf_mask;
      while (m_sf != 0u) {
        const int s_lane = __ffs(static_cast<int>(m_sf)) - 1;
        m_sf &= (m_sf - 1u);
        const int owner = __shfl_sync(0xffffffffu, my_owner, s_lane);
        const long long pbase = sPeer0[owner];
        int4* dst_sf = reinterpret_cast<int4*>(pbase + tok_sf_off);
        for (int vi = lane; vi < H_sf_v4; vi += 32) __stbl(dst_sf + vi, __ldbl(src_sf_v4 + vi));
        if (push_disp != 0) {
          int4* dst_d = reinterpret_cast<int4*>(pbase + tok_disp_off);
          for (int vi = lane; vi < H_v4; vi += 32) {
            const uint4 dv = __ldbl(src_fp4_v4 + vi);
            __stbl(dst_d + vi, *reinterpret_cast<const int4*>(&dv));
          }
        }
      }
      if (push_disp == 0) {
        uint4* dst_disp = reinterpret_cast<uint4*>(local_disp + static_cast<long long>(tok) * H_half);
        for (int vi = lane; vi < H_v4; vi += 32) {
          const uint4 dv = __ldbl(src_fp4_v4 + vi);
          asm volatile("ppu.st.global.bl.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(dst_disp + vi), "r"(dv.x), "r"(dv.y), "r"(dv.z), "r"(dv.w) : "memory");
        }
      }
      __syncwarp();
    }
  }


  __syncwarp();
  if (lane == 0) {
    if (push_disp != 0) {
      __ppu_wait_remote_vstcnt(0);
    }
    __ppu_threadfence_system_uncache();
  }
  {
    void* arrived_ptr = ctrl + 4;

  __syncwarp();
  if ((threadIdx.x & 31u) == 0u) {
    asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    constexpr unsigned int kFinishTag = 0x80000000u;
    unsigned int* counter = reinterpret_cast<unsigned int*>(arrived_ptr);
    unsigned int add_val = (blockIdx.x == 0) ? (kFinishTag - static_cast<unsigned int>(num_ctas - 1)) : 1u;
    unsigned int old_val;
    asm volatile("ppu.atom.add.release.gpu.global.u32 %0, [%1], %2;"
                 : "=r"(old_val) : "l"(counter), "r"(add_val) : "memory");
    unsigned int new_val;
    do {
      asm volatile("ppu.ld.acquire.gpu.global.b32 %0, [%1];"
                   : "=r"(new_val) : "l"(counter) : "memory");
    } while (((new_val ^ old_val) & kFinishTag) == 0u);
  }
  __syncthreads();

  }

  // Loop over destination groups so even small grids (num_ctas < ep_size) notify every rank.
  // Publish both the 64-bit sideband (bit 12 = XOR64 layout, bit 13 = duplicate-slot flag)
  // and legacy 32-bit arrival so all calling modes within the same version interoperate
  // (routed-only, precomputed-shared, and full shared+routed on one communicator).
  // All ranks in an EP communicator are required to run the same code version.
  const int group_width = allow_helpers ? min(8, ep_size) : 1;
  const bool any_dup = (__ldbl(reinterpret_cast<const unsigned int*>(own_base + 10092)) == gen);
  const unsigned int extra_flags = 0x1000u | (any_dup ? 0x2000u : 0u);
  const bool summarize_owners = group_width == 8 && ep_size % 8 == 0 &&
      hidden == 5120 && (topk == 3 || topk == 6);
  const int group_step = num_ctas * group_width;
  for (int first = cta_id * group_width; first < ep_size; first += group_step) {
    const int owners = min(group_width, ep_size - first);
    const long long off = off_staging_cnt + static_cast<long long>(parity) * num_experts * 4ll;
    unsigned int upper = 0u;
    auto publish_count = [&](int owner, int le) -> unsigned int {
      const int index = (first + owner) * e_local + le;
      const unsigned int val = min(static_cast<unsigned int>(raw_stride), __ldbl(send_cnt + index));
      __stbl(send_cnt + index, 0u);
      auto* dst_counts = reinterpret_cast<unsigned int*>(sPeer0[first + owner] + off);
      __stbl(dst_counts + my_rank * e_local + le, val);
      return val;
    };
    auto* owner_rows = reinterpret_cast<unsigned short*>(smem_ptr);
    if (summarize_owners && e_local <= 8 && bdim >= 64) {
      // A subgroup of eight lanes publishes one compact owner's expert counts.
      const int owner = tid >> 3, le = lane & 7;
      if (owner < owners && le < e_local) upper = publish_count(owner, le);
      unsigned int count = upper;
      #pragma unroll
      for (int d = 4; d; d >>= 1) count += __shfl_xor_sync(0xffffffffu, count, d);
      if (!le && owner < owners) owner_rows[owner] = min(count, 65535u);
    } else if (summarize_owners && e_local <= 16 && bdim >= 128) {
      // A 16-lane subgroup publishes one owner's expert counts (e.g., EP32 E=416 e_local=13).
      const int owner = tid >> 4, le = lane & 15;
      if (owner < owners && le < e_local) upper = publish_count(owner, le);
      unsigned int count = upper;
      #pragma unroll
      for (int d = 8; d; d >>= 1) count += __shfl_xor_sync(0xffffffffu, count, d);
      if (!le && owner < owners) owner_rows[owner] = min(count, 65535u);
    } else if (summarize_owners) {
      for (int owner = warp; owner < owners; owner += num_warps) {
        unsigned int count = 0u;
        for (int le = lane; le < e_local; le += 32) {
          const unsigned int rows = publish_count(owner, le);
          upper = max(upper, rows);
          count += rows;
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) count += __shfl_xor_sync(0xffffffffu, count, d);
        if (!lane) owner_rows[owner] = min(count, 65535u);
      }
    } else {
      for (int i = tid; i < owners * e_local; i += bdim) {
        const int owner = i / e_local;
        upper = max(upper, publish_count(owner, i - owner * e_local));
      }
    }
    unsigned int* partial = reinterpret_cast<unsigned int*>(smem_ptr) + 4;
    #pragma unroll
    for (int j = 16; j; j >>= 1) upper = max(upper, __shfl_xor_sync(0xffffffffu, upper, j));
    if (!lane) partial[warp] = upper;
    if (summarize_owners) {
      // Gather all eight owner totals before broadcasting this source's vector.
      __syncthreads();
      if (tid < owners) {
        auto* loads = reinterpret_cast<int4*>(sPeer0[first + tid] + 12288);
        __stbl(loads + my_rank, *reinterpret_cast<const int4*>(owner_rows));
      }
    }
    // Every producer releases its count and owner stores before warp zero publishes arrivals.
    __ppu_threadfence_system_uncache();
    __syncthreads();
    if (!warp) {
      upper = lane < num_warps ? partial[lane] : 0u;
      #pragma unroll
      for (int j = 16; j; j >>= 1) upper = max(upper, __shfl_xor_sync(0xffffffffu, upper, j));
      if (lane < owners) {
        const unsigned long long dst = sPeer0[first + lane];
        auto* detail = reinterpret_cast<unsigned long long*>(dst + 10240);
        __stbl(detail + my_rank,
               (static_cast<unsigned long long>(gen) << 32) |
               extra_flags | (min(upper, 768u) << 2) | (allow_helpers ? 2u : 0u) | (push_disp ? 1u : 0u));
        __ppu_threadfence_system_uncache();
        __stbl(reinterpret_cast<unsigned int*>(dst + 256) + my_rank,
               (gen << 1) | (push_disp ? 1u : 0u));
        __ppu_threadfence_system_uncache();
        if (!cta_id && first + group_step >= ep_size && !lane) prof_ts[1] = clock64();
      }
    }
    __syncthreads();
  }

  }
  __syncthreads();
  {

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = __ppu_read_firstlane(tid >> 5);
  const int lane = tid & 31;
  const int bdim = 512;
  const int wm = warp % 4;
  const int wn = warp / 4;
  const int r4 = lane >> 2;
  const int c4 = lane & 3;
  const int cta_id = static_cast<int>(blockIdx.x);

  const unsigned long long* peer_bases = reinterpret_cast<const unsigned long long*>(peer_bases_ptr);
  const unsigned long long own_base = peer_bases[my_rank];
  unsigned int* ctrl = reinterpret_cast<unsigned int*>(own_base + 0);
  const unsigned int gen = __ldbl(ctrl + 7) + 1u;
  const unsigned int parity = gen & 1u;
  unsigned int* copy_ready = reinterpret_cast<unsigned int*>(copy_ready_ptr);

  // sTicket & sPeerBase sit at the very top of SMEM (untouched across all phases!)
  unsigned int* sTicket = reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned char*>(smem_ptr) + 242432);
  unsigned long long* sPeerBase = reinterpret_cast<unsigned long long*>(sTicket + 8);
  if (tid < ep_size && tid < 44) sPeerBase[tid] = peer_bases[tid];
  auto get_peer_base = [&](int r) -> unsigned long long {
    return (r < 44) ? sPeerBase[r] : __ldg(peer_bases + r);
  };

  // Coprime full-M-block rank interleaver: bijection on [0, n_full), identity on tail block (p == n_full)!
  auto perm_full_mb = [](int p, int n_full, int ep) -> int {
    if (p >= n_full || n_full <= 2 || ep <= 1) return p;
    int st = n_full / ep;
    if (st <= 1) return p;
    while (st < n_full) {
      int a = st, b = n_full;
      while (b != 0) { int t = a % b; a = b; b = t; }
      if (a == 1) break;
      ++st;
    }
    return (p * st) % n_full;
  };

  // =========================================================================
  // Phase 0b (part 1): Wait dispatch_arrivals & compute deterministic metadata in SMEM (~3 us!)
  // =========================================================================
  const auto* legacy = reinterpret_cast<const unsigned int*>(own_base + 256);
  const auto* side = reinterpret_cast<const unsigned long long*>(own_base + 10240);
  // Each warp polls one group of 32 sources. All registered tiles have at least two warps.
  if (warp * 32 < ep_size) {
    unsigned long long msg = 0ull;
    unsigned int pushed = 0u;
    if (tid < ep_size) {
      for (;;) {
        asm volatile("ppu.ld.acquire.gpu.global.b64 %0, [%1];" :
                     "=l"(msg) : "l"(side + tid) : "memory");
        if ((msg >> 32) == gen) {
          pushed = static_cast<unsigned int>(msg) & 1u;
          break;
        }
        unsigned int legacy_word;
        asm volatile("ppu.ld.acquire.gpu.global.b32 %0, [%1];" :
                     "=r"(legacy_word) : "l"(legacy + tid) : "memory");
        if ((legacy_word >> 1) == gen) {
          pushed = legacy_word & 1u;
          asm volatile("" ::: "memory");
          msg = __ldbl(side + tid);
          break;
        }
      }
    }
    const bool current = (msg >> 32) == gen;
    const unsigned int pushmask = __ballot_sync(0xffffffffu, pushed);
    const bool all_xor64 = __all_sync(0xffffffffu, tid >= ep_size || (current && (msg & 0x1000u)));
    const bool any_dup_flag = __any_sync(0xffffffffu, tid < ep_size && current && (msg & 0x2000u));
    const bool agree_helpers = __all_sync(0xffffffffu, tid >= ep_size || (current && (msg & 2u)));
    unsigned int bound = tid < ep_size ? (static_cast<unsigned int>(msg) >> 2) & 1023u : 0u;
    #pragma unroll
    for (int step = 16; step; step >>= 1) bound += __shfl_xor_sync(0xffffffffu, bound, step);
    if (!lane) {
      sTicket[warp] = pushmask;
      sTicket[2 + warp] = (bound << 3) | (all_xor64 ? 4u : 0u)
                          | (any_dup_flag ? 2u : 0u) | (agree_helpers ? 1u : 0u);
    }
  }
  __syncthreads();
  const unsigned long long src_pushed_mask = sTicket[0] |
      (ep_size > 32 ? static_cast<unsigned long long>(sTicket[1]) << 32 : 0ull);
  const unsigned int low_flags = sTicket[2];
  const unsigned int high_flags = ep_size > 32 ? sTicket[3] : 5u;  // AND identity, zero count
  const int scatter_mask = (low_flags & high_flags & 4u) ? 63 : 0;
  const bool any_dup = ((low_flags | high_flags) & 2u) != 0u;
  const unsigned int group_upper = (low_flags >> 3) + (high_flags >> 3);
  if (cta_id == 0 && tid == 0)
    __stbl(reinterpret_cast<unsigned int*>(own_base + 10088),
           static_cast<unsigned int>(scatter_mask));


  const int logical_local=num_experts/ep_size;
  const bool borrowed = allow_helpers &&
      (ep_size == 4 || ep_size == 8 || ep_size == 16 || ep_size == 32 || ep_size == 64) &&
      num_experts + 8 * ep_size <= 1024 && logical_local + 8 <= 256 &&
      static_cast<long long>(raw_stride) * ep_size * topk >= 768;
  const int peers_per_group=min(ep_size,8);
  // The sender upper bounds may be attained by different experts. Only the
  // actual owner-load range can rule out a transfer on a balanced group.
  bool consider_split = false;
  bool consider = (low_flags & high_flags & 1u) && group_upper >= 768u;
  unsigned int min_helper_rows = 768u;
  const bool have_owner_rows = ep_size % 8 == 0 && hidden == 5120 && (topk == 3 || topk == 6);
  const bool compact_decode = have_owner_rows && inter == 2304 &&
      ((topk == 3 && logical_local == 3) || (topk == 6 && logical_local == 7));
  if (borrowed && consider && have_owner_rows) {
    const auto* packed = reinterpret_cast<const unsigned int*>(own_base + 12288);
    auto* group_loads = reinterpret_cast<unsigned int*>(smem_ptr);
    for (int owner = warp; owner < 8; owner += bdim / 32) {
      unsigned int sum = 0u;
      bool overflow = false;
      for (int sr = lane; sr < ep_size; sr += 32) {
        unsigned int word = __ldbl(packed + 4 * sr + (owner >> 1));
        unsigned int rows = (word >> (16 * (owner & 1))) & 65535u;
        overflow |= rows == 65535u;
        sum += rows;
      }
      const bool saturated = __any_sync(0xffffffffu, overflow);
      #pragma unroll
      for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
      if (!lane) group_loads[owner] = saturated ? ~0u : sum;
    }
    __syncthreads();
    unsigned int lo = group_loads[lane & 7], hi = lo;
    #pragma unroll
    for (int d = 4; d; d >>= 1) {
      lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, d));
      hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, d));
    }
    // A move requires rows < gap. The lower 384-row threshold is available
    // only at an exact gap of at least 1536. A saturated summary cannot rule it out.
    const unsigned int gap = hi == ~0u ? ~0u : hi - lo;
    consider = gap > 768u;
    // The exact hottest expert cannot exceed its owner's total number of rows.
    // A saturated owner summary proceeds to exact counts.
    consider_split = (allow_helpers & 2) && compact_decode && consider && hi >= 4096u;
    __syncthreads();  // Release the scratch words before count-table reuse.
  }
  const int first=(my_rank/peers_per_group)*peers_per_group;
  const unsigned* counts=(const unsigned*)(own_base+off_staging_cnt)+parity*num_experts;
  int* saved=(int*)(own_base+((off_scatter + 2ll * raw_stride * hidden * topk * 2ll + 511ll) & ~511ll));
  int* exports=saved+8;
  // The first 2048 bytes of helper storage are reserved for metadata. Only
  // compact 3/7-expert geometry uses these additional two cut tables.
  int* home_cuts = exports + logical_local;
  int* helper_cuts = home_cuts + logical_local;
  int* any_split = helper_cuts + 8;
  bool splitting = false;
  bool moving=false;
  if(borrowed && consider){
    if(!cta_id){
      const int cells=peers_per_group*logical_local;
      int* freq=(int*)smem_ptr;
      int* dest=freq+cells;
      int* retained=dest+cells;
      for (int idx = tid; idx < ep_size * peers_per_group; idx += bdim) {
        const auto* arrivals = reinterpret_cast<const unsigned long long*>(get_peer_base(first + idx / ep_size) + 10240) + (idx % ep_size);
        unsigned long long obs;
        do { asm volatile("ppu.ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(obs) : "l"(arrivals) : "memory"); } while ((obs >> 32) != gen);
      }
      __syncthreads();
      if (compact_decode) {
        // Eight lanes sum one expert across the physical source ranks.
        for (int j = tid / 8; j < cells; j += bdim / 8) {
          const int owner = first + j / logical_local;
          const auto* c = reinterpret_cast<const unsigned*>(
              get_peer_base(owner) + off_staging_cnt) + parity * num_experts + j % logical_local;
          int rows = 0;
          for (int sr = lane % 8; sr < ep_size; sr += 8) rows += __ldbl(c + sr * logical_local);
          #pragma unroll
          for (int d = 4; d; d >>= 1) rows += __shfl_xor_sync(__activemask(), rows, d);
          if (lane % 8 == 0) {
            freq[j] = rows;
            dest[j] = -1;
            if (consider_split) retained[j] = 0;
          }
        }
      } else {
        for (int j = tid; j < cells; j += bdim) {
          const auto* c = reinterpret_cast<const unsigned*>(
              get_peer_base(first + j / logical_local) + off_staging_cnt) + parity * num_experts;
          int rows = 0;
          for (int sr = 0; sr < ep_size; ++sr) {
            rows += __ldbl(c + sr * logical_local + j % logical_local);
          }
          freq[j] = rows;
          dest[j] = -1;
        }
      }
      __syncthreads();
      if (tid < 8) {
        __stbl(saved + tid, -1);
        if (consider_split) __stbl(helper_cuts + tid, 0);
      }
      __syncthreads();
      if (tid < peers_per_group) {
        // One lane owns each peer's load and its next free helper slot. All
        // lanes choose the same move before its owner updates the saved plan.
        const unsigned members = (1u << peers_per_group) - 1u;
        auto group_max = [&](int value) {
          #pragma unroll
          for (int step = 4; step; step >>= 1) {
            if (step < peers_per_group) {
              value = max(value, __shfl_xor_sync(members, value, step));
            }
          }
          return value;
        };
        auto first_lane = [&](bool selected) {
          return __ffs(__ballot_sync(members, selected) & members) - 1;
        };
        int load = 0, slots = 0;
        int top = 0, second = 0, top_id = -1;
        for (int e = 0; e < logical_local; ++e) {
          const int j = lane * logical_local + e;
          const int rows = freq[j];
          load += rows;
          if (compact_decode) {
            if (rows > top) {
              second = top;
              top = rows;
              top_id = j;
            } else {
              second = max(second, rows);
            }
          }
        }
        int dominant = -1;
        if (compact_decode) {
          const int hottest = group_max(top);
          if (hottest >= 1536) min_helper_rows = 384u;
          if (consider_split && hottest >= 4096) {
            const int home = first_lane(top == hottest);
            const int runner_up = group_max(lane == home ? second : top);
            if (runner_up < 4096 && runner_up <= hottest / 2) {
              dominant = __shfl_sync(members, top_id, home);
            }
          }
        }
        if (!lane) atomicExch((unsigned*)(own_base+11264), 0u);
        unsigned live = members, sends = 0, recvs = 0;
        bool local_split = false;
        const int per_lane = (logical_local + peers_per_group - 1) / peers_per_group;
        for (int pass = 0; pass < peers_per_group * 9 && live; ++pass) {
          const int home_score = (live >> lane & 1u) ? load : -1;
          const int helper_score = slots < 8 ? -load : (-2147483647 - 1);
          const int high = group_max(home_score), neg_low = group_max(helper_score);
          if (neg_low == (-2147483647 - 1)) break;
          const int home = first_lane(home_score == high);
          const int helper = first_lane(helper_score == neg_low);
          if (home == helper) break;
          const int delta = high + neg_low;
          // The reduced price is available only at the initial gap of at least 1536.
          if (!pass && delta < 1536) min_helper_rows = 768u;
          if (delta < static_cast<int>(min_helper_rows)) break;
          int best = -1, local_cost = 0;
          const int begin = lane * per_lane;
          for (int e = begin; e < min(begin + per_lane, logical_local); ++e) {
            const int j = home * logical_local + e;
            const int rows = freq[j];
            if (dest[j] < 0 && rows >= static_cast<int>(min_helper_rows) &&
                rows < delta && rows > local_cost) {
              local_cost = rows;
              best = j;
            }
          }
          int cost = group_max(local_cost);
          // Each lane scans a contiguous ID range. The lowest winning lane
          // therefore reproduces the serial lowest-expert-ID tie break.
          best = __shfl_sync(members, best, first_lane(local_cost == cost));
          int keep = 0;
          if (dominant >= 0 && dominant / logical_local == home && dest[dominant] < 0 &&
              delta >= 2 * static_cast<int>(min_helper_rows)) {
            const int rows = freq[dominant];
            const int prefix = ((rows - delta / 2 + 128) / 256) * 256;
            const int suffix = rows - prefix;
            if (rows >= high - rows && prefix >= 256 &&
                suffix >= static_cast<int>(min_helper_rows) &&
                min(suffix, delta - suffix) > min(cost, delta - cost)) {
              best = dominant;
              keep = prefix;
              cost = suffix;
              local_split |= first + home == my_rank || first + helper == my_rank;
            }
          }
          if (best < 0) {
            live &= ~(1u << home);
            continue;
          }
          const int slot = __shfl_sync(members, slots, helper);
          if (lane == home) load -= cost;
          if (lane == helper) { load += cost; ++slots; }
          if (!lane) {
            dest[best] = (first + helper) * 8 + slot;
            if (consider_split) retained[best] = keep;
            if (first + home == my_rank) sends |= 1u << helper;
            if (first + helper == my_rank) {
              recvs |= 1u << home;
              __stbl(saved + slot, first * logical_local + best);
              if (consider_split) __stbl(helper_cuts + slot, keep);
            }
          }
          __syncwarp(members);  // Publish the claim before the next expert lookup.
        }
        if (!lane) {
          if ((allow_helpers & 2) && compact_decode) {
            __stbl(any_split, static_cast<int>(local_split));
          }
          __stbl((unsigned*)(own_base + 10064), sends);
          __stbl((unsigned*)(own_base + 10068), recvs);
        }
      }
      __syncthreads();
      for (int le = tid; le < logical_local; le += bdim) {
        const int index = (my_rank - first) * logical_local + le;
        __stbl(exports + le, dest[index]);
        if (consider_split) __stbl(home_cuts + le, retained[index]);
      }
      __syncwarp();if(!lane)__ppu_threadfence_uncache();
      __syncthreads();
      if (!tid) {
        __stbl((unsigned*)(own_base + 10060), gen);
        __ppu_threadfence_uncache();
      }
    }
    if (!tid) {
      while (__ldbl((unsigned*)(own_base + 10060)) != gen)
        asm volatile("" ::: "memory");
    }
    __syncthreads();
    unsigned sends = __ldbl((unsigned*)(own_base + 10064));
    unsigned recvs = __ldbl((unsigned*)(own_base + 10068));
    moving=(sends|recvs)!=0;
    splitting = moving && consider_split && __ldbl(any_split);
    if(sends){
      auto transfer=[&](const void* vec,unsigned long long dst,long long bytes,int le,int slot){
        const uint4* src=(const uint4*)((const unsigned char*)vec+bytes*le);
        uint4* out=(uint4*)(dst+bytes*slot);
        for(long long j=cta_id*bdim+tid;j<bytes/16;j+=num_ctas*bdim){
          uint4 v=__ppu_global_ldbl_bulk_b32x4(src+j);
          __ppu_remote_store_bulk_volatile_b32x4((volatile void*)(out+j),v);
        }
      };
      const long long wb=(long long)hidden*inter;
      for(int le=0;le<logical_local;le++){
        int w=__ldbl(exports+le);
        if(w<0)continue;
        int slot=w%8;
        auto to=get_peer_base(w/8)+((off_scatter + 2ll * raw_stride * hidden * topk * 2ll + 511ll) & ~511ll)+2048;
        transfer(w1_ptr,to,wb,le,slot);to+=wb*8;
        transfer(w1sf_ptr,to,wb/16,le,slot);to+=(wb/16)*8;
        if(!(true)){
        transfer(w2_ptr,to,wb/2,le,slot);to+=(wb/2)*8;
        transfer(w2sf_ptr,to,wb/32,le,slot);
        }
      }
      __syncwarp();if(!lane){__ppu_wait_remote_vstcnt(0);__ppu_threadfence_system_uncache();}
      {void* arrived_ptr=ctrl+4;

  __syncwarp();
  if ((threadIdx.x & 31u) == 0u) {
    asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    constexpr unsigned int kFinishTag = 0x80000000u;
    unsigned int* counter = reinterpret_cast<unsigned int*>(arrived_ptr);
    unsigned int add_val = (blockIdx.x == 0) ? (kFinishTag - static_cast<unsigned int>(num_ctas - 1)) : 1u;
    unsigned int old_val;
    asm volatile("ppu.atom.add.release.gpu.global.u32 %0, [%1], %2;"
                 : "=r"(old_val) : "l"(counter), "r"(add_val) : "memory");
    unsigned int new_val;
    do {
      asm volatile("ppu.ld.acquire.gpu.global.b32 %0, [%1];"
                   : "=r"(new_val) : "l"(counter) : "memory");
    } while (((new_val ^ old_val) & kFinishTag) == 0u);
  }
  __syncthreads();

      }
      if(!tid){
        for(int dst=cta_id;dst<peers_per_group;dst+=num_ctas){
          if((sends>>dst)&1u){
            __stbl((unsigned*)(get_peer_base(first+dst)+9472)+my_rank,gen);
            __ppu_threadfence_system_uncache();
          }
        }
      }
    }
    if(tid<peers_per_group && (recvs>>tid&1)){
      while(__ldbl((unsigned*)(own_base+9472)+first+tid)!=gen)asm volatile("":::"memory");
    }
    __syncthreads();
  }
  const int e_local = logical_local +
      (moving && __ldbl((unsigned*)(own_base + 10068)) ? 8 : 0);
  auto split_cut = [&](int le) {
    if (!splitting) return 0;
    return le < logical_local ? __ldbl(home_cuts + le)
                              : __ldbl(helper_cuts + le - logical_local);
  };
  auto assigned_rows = [&](int le, int total, int cut) {
    return cut == 0 ? total : (le < logical_local ? cut : total - cut);
  };
  auto expert_counts_ptr = [&](int le, int cut) -> const unsigned* {
    if (le < logical_local) {
      return (moving && __ldbl(exports + le) >= 0 && cut == 0)
          ? nullptr : (counts + le);
    }
    const int ge = __ldbl(saved + le - logical_local);
    if (ge < 0) return nullptr;
    const auto* remote = reinterpret_cast<const unsigned*>(
        get_peer_base(ge / logical_local) + off_staging_cnt);
    return remote + parity * num_experts + ge % logical_local;
  };

  const int bm = 256;
  const int n_blks_l1 = (inter * 2) / 256;
  const int n_blks_l2 = hidden / 256;
  const long long cnt_p_off = off_staging_cnt + static_cast<long long>(parity) * static_cast<long long>(num_experts) * 4ll;
  const long long tok_p_off = off_staging_tok + static_cast<long long>(parity) * static_cast<long long>(num_experts) * raw_stride * 4ll;
  const long long sf_p_off = off_staging_sf + static_cast<long long>(parity) * static_cast<long long>(ep_size) * raw_stride * (hidden >> 5);
  const unsigned int* staging_cnt = reinterpret_cast<const unsigned int*>(own_base + cnt_p_off);
  const unsigned int* staging_tok = reinterpret_cast<const unsigned int*>(own_base + tok_p_off);
  const unsigned short* staging_sf = reinterpret_cast<const unsigned short*>(own_base + sf_p_off);
  int* recv_stats = reinterpret_cast<int*>(recv_stats_ptr);

  if(moving && has_recv_stats && !cta_id) {
    for(int le=tid;le<logical_local;le+=bdim) {
      unsigned c=0;for(int peer=0;peer<ep_size;peer++)c+=__ldbl(counts+peer*logical_local+le);
      if(c)atomicAdd(recv_stats+le,c);
    }
  }
  if (any_dup && has_recv_stats != 0 && !cta_id) {
    // Staged descriptors always belong to the logical owner, including exported rows.
    // Give each (expert, source) list to a warp; lanes load adjacent physical rows.
    for (int list = warp; list < num_experts; list += 16) {
      const int le = list / ep_size;
      const int peer = list % ep_size;
      const unsigned int cnt = __ldbl(counts + peer * logical_local + le);
      if (!cnt) continue;
      const long long base = static_cast<long long>(list) * raw_stride;
      unsigned int extra = 0u;
      for (unsigned int pos = lane; pos < cnt; pos += 32) {
        extra += __ldbl(staging_tok + base + pos) >> 26;
      }
      #pragma unroll
      for (int step = 16; step; step >>= 1) {
        extra += __shfl_xor_sync(0xffffffffu, extra, step);
      }
      if (!lane && extra) atomicAdd(recv_stats + le, static_cast<int>(extra));
    }
  }
  int* sCnt = reinterpret_cast<int*>(smem_ptr);
  int* sSortE = sCnt + 256;
  int* sSortC = sSortE + 256;
  int* sMbOff = sSortC + 256;
  int* sNActive = sMbOff + 257;
  int* sMb2Off = sNActive + 1;
  (void)sMb2Off;
  int* sRankPref = reinterpret_cast<int*>(reinterpret_cast<unsigned char*>(smem_ptr) + 5152);
  // Order compact GEMM rows from this compute rank first. All peer storage,
  // masks, source descriptors and scatter destinations still use physical ranks.
  // Both halves of a split must enumerate the same physical sources. Whole
  // experts on these two ranks can use the same order without changing their rows.
  const int origin = splitting ? 0 : my_rank;
  auto physical_source = [&](int ordinal) -> int {
    if (compact_decode && topk == 3) {
      const int source = origin + ordinal;
      return source < ep_size ? source : source - ep_size;
    }
    return ordinal;
  };

  // Store each source's exclusive start in the assigned row coordinates. A
  // borrowed suffix can start inside source zero, whose start is then negative.
  // In both gather loops, (row - start) is the original per-source staging index.
  // The fused, copy-CTA-free kernel also serves ranks with no input rows.
  constexpr bool end_prefix = 0;
  const bool subgroup_prefix = (!end_prefix && compact_decode && ep_size == 8) ||
                               ep_size == 16 || ep_size == 32 || ep_size == 64;
  if (subgroup_prefix) {
    const int width = min(ep_size, 32);
    const int peer_lane = lane & (width - 1);
    for (int block = 0; block < e_local * width; block += bdim) {
      const int le = (block + tid) / width;
      const int cut = le < e_local ? split_cut(le) : 0;
      const int offset = le < logical_local ? 0 : cut;
      const auto* src = le < e_local ? expert_counts_ptr(le, cut) : nullptr;
      int carry = 0;
      for (int base = 0; base < ep_size; base += width) {
        const int peer = base + peer_lane;
        const int rows = src ? __ldbl(src + physical_source(peer) * logical_local) : 0;
        int sum = rows;
        #pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
          const int prev = __shfl_up_sync(0xffffffffu, sum, step);
          if (peer_lane >= step) sum += prev;
        }
        sum += carry;
        if (le < e_local) {
          sRankPref[le * ep_size + peer] = end_prefix ? sum : sum - rows - offset;
        }
        if (le < e_local && peer + 1 == ep_size) {
          sCnt[le] = assigned_rows(le, sum, cut);
          if (!moving && cta_id == 0 && sum > 0 && has_recv_stats != 0) atomicAdd(recv_stats + le, sum);
        }
        if (base + width < ep_size) carry = __shfl_sync(0xffffffffu, sum, 31);
      }
    }
  } else {
    for (int le = tid; le < e_local; le += bdim) {
      int sum = 0;
      const int cut = split_cut(le);
      const int offset = le < logical_local ? 0 : cut;
      const auto* src = moving ? expert_counts_ptr(le, cut) : (counts + le);
      if (src) {
        for (int r = 0; r < ep_size; ++r) {
          if (!end_prefix) sRankPref[le * ep_size + r] = sum - offset;
          sum += __ldbl(src + physical_source(r) * logical_local);
          if (end_prefix) sRankPref[le * ep_size + r] = sum;
        }
      } else {
        for (int r = 0; r < ep_size; ++r) {
          sRankPref[le * ep_size + r] = 0;
        }
      }
      sCnt[le] = assigned_rows(le, sum, cut);
      if (!moving && cta_id == 0 && sum > 0 && has_recv_stats != 0) {
        atomicAdd(recv_stats + le, sum);
      }
    }
  }
  __syncthreads();

  // All lanes rank one expert together. The original expert id breaks equal-count ties.
  const bool warp_sort = subgroup_prefix || (3 > 0 && (ep_size == 4 || ep_size == 8));
  auto priority=[&](int rows){return rows ? 32-__clz((unsigned)((rows+256-1)/256)) : 0; };
  if (e_local<=bdim) {
    const int count=tid<e_local?sCnt[tid]:0;
    const int level=priority(count);
    int rank=0;
    for(int base=0;base<e_local;base+=32){
      const int le=base+lane, value=le<e_local?priority(sCnt[le]):0;
      unsigned equal=0xffffffffu, greater=0;
      #pragma unroll
      for(int bit=4;bit>=0;--bit){
        unsigned mask=__ballot_sync(0xffffffffu,((value>>bit)&1)!=0);
        if((level>>bit)&1)equal&=mask;
        else {greater |= equal&mask;equal&=~mask;}
      }
      unsigned earlier=base+32<=tid?0xffffffffu:(base>tid?0u:((1u<<(tid&31))-1u));
      rank+=__popc(greater|(equal&earlier));
    }
    if(count){sSortE[rank]=tid;sSortC[rank]=count;}
  } else if (warp_sort) {
    for (int le = tid >> 5; le < e_local; le += bdim >> 5) {
      int c = sCnt[le];
      if (c > 0) {
        int rk = 0;
        for (int base = 0; base < e_local; base += 32) {
          int j = base + (tid & 31);
          int cj = j < e_local ? sCnt[j] : 0;
          rk += __popc(__ballot_sync(0xffffffffu, cj > c || (cj == c && j < le)));
        }
        if ((tid & 31) == 0) {
          sSortE[rk] = le;
          sSortC[rk] = c;
        }
      }
    }
  } else {
    for (int le = tid; le < e_local; le += bdim) {
      int c = sCnt[le];
      if (c > 0) {
        int rk = 0;
        #pragma unroll 4
        for (int j = 0; j < e_local; ++j) {
          int cj = sCnt[j];
          if (cj > c || (cj == c && j < le)) ++rk;
        }
        sSortE[rk] = le;
        sSortC[rk] = c;
      }
    }
  }
  __syncthreads();

  const int bm_shift = __ffs(256) - 1;
  (void)bm_shift;
  const int bm_mask = 255;
  // One warp scans the sorted block counts, including the final partial warp.
  if (warp_sort && !0) {
    if (warp == 0) {
      int active = 0;
      for (int base = 0; base < e_local; base += 32) {
        int j = base + lane;
        active += __popc(__ballot_sync(0xffffffffu, j < e_local && sCnt[j] > 0));
      }
      int off = 0;
      for (int base = 0; base < active; base += 32) {
        int j = base + lane;
        int v = j < active ? ((sSortC[j] + bm_mask) >> bm_shift) : 0;
        int sum = v;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          int prev = __shfl_up_sync(0xffffffffu, sum, d);
          if (lane >= d) sum += prev;
        }
        if (j < active) sMbOff[j] = off + sum - v;
        off += __shfl_sync(0xffffffffu, sum, 31);
      }
      if (lane == 0) { *sNActive = active; sMbOff[active] = off; }
    }
  } else if (tid == 0) {
    int n_act = 0;
    #pragma unroll 4
    for (int le = 0; le < e_local; ++le) if (sCnt[le] > 0) ++n_act;
    *sNActive = n_act;
    int mb_off = 0;
    #pragma unroll 4
    for (int i = 0; i < n_act; ++i) {
      sMbOff[i] = mb_off;
      mb_off += ((sSortC[i] + bm_mask) >> bm_shift);
    }
    sMbOff[n_act] = mb_off;

  }
  __syncthreads();


  const int n_act = *sNActive;
  const int total_mbs = sMbOff[n_act];

  // Find the last start at or before row. Repeated starts skip empty sources.
  auto find_source_rank = [&](const int* starts, int row, int& start) -> int {
    int rank = 0;
    if (end_prefix) {
      start = 0;
      for (int peer = 0; peer < ep_size; ++peer) {
        const int end = starts[peer];
        if (row < end) return peer;
        start = end;
      }
      return 0;
    }
    if (ep_size == 64) {
      #pragma unroll
      for (int step = 32; step > 0; step >>= 1) {
        const int probe = rank + step;
        if (starts[probe] <= row) rank = probe;
      }
    } else {
      while (rank + 1 < ep_size && starts[rank + 1] <= row) ++rank;
    }
    start = starts[rank];
    return rank;
  };

  // =========================================================================
  // OVERLAPPED SPLIT: Copy CTAs pull dispatch_data -> l1_acts while Compute CTAs build tasks + l1_sf!
  // =========================================================================
  if (cta_id < 3) {
    if (cta_id == 0 && tid == 0) reinterpret_cast<unsigned long long*>(own_base + 64)[2] = clock64();
    const int H_half = hidden >> 1;
    const long long disp_p_off = off_dispatch + static_cast<long long>(parity) * static_cast<long long>(ep_size) * raw_stride * H_half;
    unsigned char* l1_dst_all = reinterpret_cast<unsigned char*>(l1acts_ptr);
    unsigned long long* sRemAddr = reinterpret_cast<unsigned long long*>(reinterpret_cast<unsigned char*>(smem_ptr) + 20608);
    unsigned long long* sLocAddr = sRemAddr + 256;
    unsigned short* sRemRow = reinterpret_cast<unsigned short*>(sLocAddr + 256);
    unsigned short* sLocRow = sRemRow + 256;
    unsigned int* sCounts = reinterpret_cast<unsigned int*>(sLocRow + 256);

    int mb_exp = 0;
    for (int mb = cta_id; mb < total_mbs; mb += 3) {
      while (mb_exp + 1 < n_act && mb >= sMbOff[mb_exp + 1]) ++mb_exp;
      const int le = sSortE[mb_exp];
      const int c = sSortC[mb_exp];
      const int p_in_e = mb - sMbOff[mb_exp];
      const int ms = ((p_in_e) << bm_shift);
      int ma = c - ms; if (ma > 256) ma = 256;
      const int* rp = sRankPref + le * ep_size;
      const int skip = end_prefix && le >= logical_local ? split_cut(le) : 0;
      const int ge=le<logical_local?my_rank*logical_local+le:__ldbl(saved+le-logical_local);
      const int home=ge/logical_local,logical_le=ge%logical_local;
      const auto home_base=home==my_rank?own_base:get_peer_base(home);
      const auto* home_tok=reinterpret_cast<const unsigned*>(home_base+tok_p_off);
      const auto* home_sf=reinterpret_cast<const unsigned short*>(home_base+sf_p_off);


      if (tid < 2) sCounts[tid] = 0u;
      __ppu_barrier_sync(0, 512, 1);
      for (int r = tid; r < ma; r += 512) {
        const int row_in_exp = ms + r + skip;
        int prev;
        const int sr = physical_source(find_source_rank(rp, row_in_exp, prev));
        const int pos = row_in_exp - prev;
        const long long tidx = (static_cast<long long>(logical_le) * ep_size + sr) * raw_stride + pos;
        const int stok = static_cast<int>((__ldbl(home_tok + tidx) >> 5) & 0x1fffffu);
        const long long src_off = static_cast<long long>(disp_p_off) + (static_cast<long long>(sr) * raw_stride + stok) * H_half;
        const int data_rank=((src_pushed_mask >> sr) & 1u) ? home : sr;
        if (data_rank == my_rank) {
          const unsigned int idx = atomicAdd(sCounts + 1, 1u);
          sLocAddr[idx] = own_base + static_cast<unsigned long long>(src_off);
          sLocRow[idx] = static_cast<unsigned short>(r);
        } else {
          const unsigned int idx = atomicAdd(sCounts + 0, 1u);
          sRemAddr[idx] = get_peer_base(data_rank) + static_cast<unsigned long long>(src_off);
          sRemRow[idx] = static_cast<unsigned short>(r);
        }
      }
      __ppu_barrier_sync(0, 512, 1);

      const int n_rem = static_cast<int>(sCounts[0]);
      const int n_loc = static_cast<int>(sCounts[1]);
      int warps_rem = 0, warps_loc = 0;
      if (n_loc == 0) {
        warps_rem = 16;
      } else if (n_rem == 0) {
        warps_loc = 16;
      } else {
        int wl = (n_loc * 16) / (ma * 2);
        if (wl < 1) wl = 1;
        if (wl > 16 - 1) wl = 16 - 1;
        warps_loc = wl;
        warps_rem = 16 - wl;
      }

      uint4* dst_mb = reinterpret_cast<uint4*>(l1_dst_all + static_cast<long long>(mb) * 256 * H_half);
      const int pitch_v4 = H_half >> 4;  // 160 for H=5120

      // Stripe 0: chunks 0..3 (RowDepth=4, 16 concurrent bulk loads/warp!)
      if (warp < warps_rem) {
        int idx = warp;
        for (; idx + 3 * warps_rem < n_rem; idx += 4 * warps_rem) {
          const uint4* s0 = reinterpret_cast<const uint4*>(sRemAddr[idx]) + lane;
          const uint4* s1 = reinterpret_cast<const uint4*>(sRemAddr[idx + warps_rem]) + lane;
          const uint4* s2 = reinterpret_cast<const uint4*>(sRemAddr[idx + 2 * warps_rem]) + lane;
          const uint4* s3 = reinterpret_cast<const uint4*>(sRemAddr[idx + 3 * warps_rem]) + lane;
          uint4* d0 = dst_mb + static_cast<int>(sRemRow[idx]) * pitch_v4 + lane;
          uint4* d1 = dst_mb + static_cast<int>(sRemRow[idx + warps_rem]) * pitch_v4 + lane;
          uint4* d2 = dst_mb + static_cast<int>(sRemRow[idx + 2 * warps_rem]) * pitch_v4 + lane;
          uint4* d3 = dst_mb + static_cast<int>(sRemRow[idx + 3 * warps_rem]) * pitch_v4 + lane;
          uint4 v00 = __ppu_remote_load_bulk_b32x4(s0 + 0), v01 = __ppu_remote_load_bulk_b32x4(s0 + 32), v02 = __ppu_remote_load_bulk_b32x4(s0 + 64), v03 = __ppu_remote_load_bulk_b32x4(s0 + 96);
          uint4 v10 = __ppu_remote_load_bulk_b32x4(s1 + 0), v11 = __ppu_remote_load_bulk_b32x4(s1 + 32), v12 = __ppu_remote_load_bulk_b32x4(s1 + 64), v13 = __ppu_remote_load_bulk_b32x4(s1 + 96);
          uint4 v20 = __ppu_remote_load_bulk_b32x4(s2 + 0), v21 = __ppu_remote_load_bulk_b32x4(s2 + 32), v22 = __ppu_remote_load_bulk_b32x4(s2 + 64), v23 = __ppu_remote_load_bulk_b32x4(s2 + 96);
          uint4 v30 = __ppu_remote_load_bulk_b32x4(s3 + 0), v31 = __ppu_remote_load_bulk_b32x4(s3 + 32), v32 = __ppu_remote_load_bulk_b32x4(s3 + 64), v33 = __ppu_remote_load_bulk_b32x4(s3 + 96);
          __ppu_global_stbl_bulk_b32x4(d0 + 0, v00); __ppu_global_stbl_bulk_b32x4(d0 + 32, v01); __ppu_global_stbl_bulk_b32x4(d0 + 64, v02); __ppu_global_stbl_bulk_b32x4(d0 + 96, v03);
          __ppu_global_stbl_bulk_b32x4(d1 + 0, v10); __ppu_global_stbl_bulk_b32x4(d1 + 32, v11); __ppu_global_stbl_bulk_b32x4(d1 + 64, v12); __ppu_global_stbl_bulk_b32x4(d1 + 96, v13);
          __ppu_global_stbl_bulk_b32x4(d2 + 0, v20); __ppu_global_stbl_bulk_b32x4(d2 + 32, v21); __ppu_global_stbl_bulk_b32x4(d2 + 64, v22); __ppu_global_stbl_bulk_b32x4(d2 + 96, v23);
          __ppu_global_stbl_bulk_b32x4(d3 + 0, v30); __ppu_global_stbl_bulk_b32x4(d3 + 32, v31); __ppu_global_stbl_bulk_b32x4(d3 + 64, v32); __ppu_global_stbl_bulk_b32x4(d3 + 96, v33);
        }
        for (; idx + warps_rem < n_rem; idx += 2 * warps_rem) {
          const uint4* s0 = reinterpret_cast<const uint4*>(sRemAddr[idx]) + lane;
          const uint4* s1 = reinterpret_cast<const uint4*>(sRemAddr[idx + warps_rem]) + lane;
          uint4* d0 = dst_mb + static_cast<int>(sRemRow[idx]) * pitch_v4 + lane;
          uint4* d1 = dst_mb + static_cast<int>(sRemRow[idx + warps_rem]) * pitch_v4 + lane;
          uint4 v00 = __ppu_remote_load_bulk_b32x4(s0 + 0), v01 = __ppu_remote_load_bulk_b32x4(s0 + 32), v02 = __ppu_remote_load_bulk_b32x4(s0 + 64), v03 = __ppu_remote_load_bulk_b32x4(s0 + 96);
          uint4 v10 = __ppu_remote_load_bulk_b32x4(s1 + 0), v11 = __ppu_remote_load_bulk_b32x4(s1 + 32), v12 = __ppu_remote_load_bulk_b32x4(s1 + 64), v13 = __ppu_remote_load_bulk_b32x4(s1 + 96);
          __ppu_global_stbl_bulk_b32x4(d0 + 0, v00); __ppu_global_stbl_bulk_b32x4(d0 + 32, v01); __ppu_global_stbl_bulk_b32x4(d0 + 64, v02); __ppu_global_stbl_bulk_b32x4(d0 + 96, v03);
          __ppu_global_stbl_bulk_b32x4(d1 + 0, v10); __ppu_global_stbl_bulk_b32x4(d1 + 32, v11); __ppu_global_stbl_bulk_b32x4(d1 + 64, v12); __ppu_global_stbl_bulk_b32x4(d1 + 96, v13);
        }
        if (idx < n_rem) {
          const uint4* s0 = reinterpret_cast<const uint4*>(sRemAddr[idx]) + lane;
          uint4* d0 = dst_mb + static_cast<int>(sRemRow[idx]) * pitch_v4 + lane;
          uint4 v00 = __ppu_remote_load_bulk_b32x4(s0 + 0), v01 = __ppu_remote_load_bulk_b32x4(s0 + 32), v02 = __ppu_remote_load_bulk_b32x4(s0 + 64), v03 = __ppu_remote_load_bulk_b32x4(s0 + 96);
          __ppu_global_stbl_bulk_b32x4(d0 + 0, v00); __ppu_global_stbl_bulk_b32x4(d0 + 32, v01); __ppu_global_stbl_bulk_b32x4(d0 + 64, v02); __ppu_global_stbl_bulk_b32x4(d0 + 96, v03);
        }
      } else {
        const int lw = warp - warps_rem;
        int idx = lw;
        for (; idx + 3 * warps_loc < n_loc; idx += 4 * warps_loc) {
          const uint4* s0 = reinterpret_cast<const uint4*>(sLocAddr[idx]) + lane;
          const uint4* s1 = reinterpret_cast<const uint4*>(sLocAddr[idx + warps_loc]) + lane;
          const uint4* s2 = reinterpret_cast<const uint4*>(sLocAddr[idx + 2 * warps_loc]) + lane;
          const uint4* s3 = reinterpret_cast<const uint4*>(sLocAddr[idx + 3 * warps_loc]) + lane;
          uint4* d0 = dst_mb + static_cast<int>(sLocRow[idx]) * pitch_v4 + lane;
          uint4* d1 = dst_mb + static_cast<int>(sLocRow[idx + warps_loc]) * pitch_v4 + lane;
          uint4* d2 = dst_mb + static_cast<int>(sLocRow[idx + 2 * warps_loc]) * pitch_v4 + lane;
          uint4* d3 = dst_mb + static_cast<int>(sLocRow[idx + 3 * warps_loc]) * pitch_v4 + lane;
          uint4 v00 = __ppu_global_ldbl_bulk_b32x4(s0 + 0), v01 = __ppu_global_ldbl_bulk_b32x4(s0 + 32), v02 = __ppu_global_ldbl_bulk_b32x4(s0 + 64), v03 = __ppu_global_ldbl_bulk_b32x4(s0 + 96);
          uint4 v10 = __ppu_global_ldbl_bulk_b32x4(s1 + 0), v11 = __ppu_global_ldbl_bulk_b32x4(s1 + 32), v12 = __ppu_global_ldbl_bulk_b32x4(s1 + 64), v13 = __ppu_global_ldbl_bulk_b32x4(s1 + 96);
          uint4 v20 = __ppu_global_ldbl_bulk_b32x4(s2 + 0), v21 = __ppu_global_ldbl_bulk_b32x4(s2 + 32), v22 = __ppu_global_ldbl_bulk_b32x4(s2 + 64), v23 = __ppu_global_ldbl_bulk_b32x4(s2 + 96);
          uint4 v30 = __ppu_global_ldbl_bulk_b32x4(s3 + 0), v31 = __ppu_global_ldbl_bulk_b32x4(s3 + 32), v32 = __ppu_global_ldbl_bulk_b32x4(s3 + 64), v33 = __ppu_global_ldbl_bulk_b32x4(s3 + 96);
          __ppu_global_stbl_bulk_b32x4(d0 + 0, v00); __ppu_global_stbl_bulk_b32x4(d0 + 32, v01); __ppu_global_stbl_bulk_b32x4(d0 + 64, v02); __ppu_global_stbl_bulk_b32x4(d0 + 96, v03);
          __ppu_global_stbl_bulk_b32x4(d1 + 0, v10); __ppu_global_stbl_bulk_b32x4(d1 + 32, v11); __ppu_global_stbl_bulk_b32x4(d1 + 64, v12); __ppu_global_stbl_bulk_b32x4(d1 + 96, v13);
          __ppu_global_stbl_bulk_b32x4(d2 + 0, v20); __ppu_global_stbl_bulk_b32x4(d2 + 32, v21); __ppu_global_stbl_bulk_b32x4(d2 + 64, v22); __ppu_global_stbl_bulk_b32x4(d2 + 96, v23);
          __ppu_global_stbl_bulk_b32x4(d3 + 0, v30); __ppu_global_stbl_bulk_b32x4(d3 + 32, v31); __ppu_global_stbl_bulk_b32x4(d3 + 64, v32); __ppu_global_stbl_bulk_b32x4(d3 + 96, v33);
        }
        for (; idx < n_loc; idx += warps_loc) {
          const uint4* s0 = reinterpret_cast<const uint4*>(sLocAddr[idx]) + lane;
          uint4* d0 = dst_mb + static_cast<int>(sLocRow[idx]) * pitch_v4 + lane;
          uint4 v00 = __ppu_global_ldbl_bulk_b32x4(s0 + 0), v01 = __ppu_global_ldbl_bulk_b32x4(s0 + 32), v02 = __ppu_global_ldbl_bulk_b32x4(s0 + 64), v03 = __ppu_global_ldbl_bulk_b32x4(s0 + 96);
          __ppu_global_stbl_bulk_b32x4(d0 + 0, v00); __ppu_global_stbl_bulk_b32x4(d0 + 32, v01); __ppu_global_stbl_bulk_b32x4(d0 + 64, v02); __ppu_global_stbl_bulk_b32x4(d0 + 96, v03);
        }
      }
      __syncwarp();
      if (lane == 0) __ppu_threadfence_uncache();
      __ppu_barrier_sync(0, 512, 1);
      if (tid == 0) __stbl(copy_ready + mb, (gen << 3) | 1u);

      // Stripe 1: chunk 4 (RowDepth=8, 8 concurrent bulk loads/warp!)
      if (warp < warps_rem) {
        int idx = warp;
        for (; idx + 7 * warps_rem < n_rem; idx += 8 * warps_rem) {
          const uint4* s0 = reinterpret_cast<const uint4*>(sRemAddr[idx]) + lane + 128;
          const uint4* s1 = reinterpret_cast<const uint4*>(sRemAddr[idx + warps_rem]) + lane + 128;
          const uint4* s2 = reinterpret_cast<const uint4*>(sRemAddr[idx + 2 * warps_rem]) + lane + 128;
          const uint4* s3 = reinterpret_cast<const uint4*>(sRemAddr[idx + 3 * warps_rem]) + lane + 128;
          const uint4* s4 = reinterpret_cast<const uint4*>(sRemAddr[idx + 4 * warps_rem]) + lane + 128;
          const uint4* s5 = reinterpret_cast<const uint4*>(sRemAddr[idx + 5 * warps_rem]) + lane + 128;
          const uint4* s6 = reinterpret_cast<const uint4*>(sRemAddr[idx + 6 * warps_rem]) + lane + 128;
          const uint4* s7 = reinterpret_cast<const uint4*>(sRemAddr[idx + 7 * warps_rem]) + lane + 128;
          uint4* d0 = dst_mb + static_cast<int>(sRemRow[idx]) * pitch_v4 + lane + 128;
          uint4* d1 = dst_mb + static_cast<int>(sRemRow[idx + warps_rem]) * pitch_v4 + lane + 128;
          uint4* d2 = dst_mb + static_cast<int>(sRemRow[idx + 2 * warps_rem]) * pitch_v4 + lane + 128;
          uint4* d3 = dst_mb + static_cast<int>(sRemRow[idx + 3 * warps_rem]) * pitch_v4 + lane + 128;
          uint4* d4 = dst_mb + static_cast<int>(sRemRow[idx + 4 * warps_rem]) * pitch_v4 + lane + 128;
          uint4* d5 = dst_mb + static_cast<int>(sRemRow[idx + 5 * warps_rem]) * pitch_v4 + lane + 128;
          uint4* d6 = dst_mb + static_cast<int>(sRemRow[idx + 6 * warps_rem]) * pitch_v4 + lane + 128;
          uint4* d7 = dst_mb + static_cast<int>(sRemRow[idx + 7 * warps_rem]) * pitch_v4 + lane + 128;
          uint4 v0 = __ppu_remote_load_bulk_b32x4(s0), v1 = __ppu_remote_load_bulk_b32x4(s1);
          uint4 v2 = __ppu_remote_load_bulk_b32x4(s2), v3 = __ppu_remote_load_bulk_b32x4(s3);
          uint4 v4 = __ppu_remote_load_bulk_b32x4(s4), v5 = __ppu_remote_load_bulk_b32x4(s5);
          uint4 v6 = __ppu_remote_load_bulk_b32x4(s6), v7 = __ppu_remote_load_bulk_b32x4(s7);
          __ppu_global_stbl_bulk_b32x4(d0, v0); __ppu_global_stbl_bulk_b32x4(d1, v1);
          __ppu_global_stbl_bulk_b32x4(d2, v2); __ppu_global_stbl_bulk_b32x4(d3, v3);
          __ppu_global_stbl_bulk_b32x4(d4, v4); __ppu_global_stbl_bulk_b32x4(d5, v5);
          __ppu_global_stbl_bulk_b32x4(d6, v6); __ppu_global_stbl_bulk_b32x4(d7, v7);
        }
        for (; idx + 3 * warps_rem < n_rem; idx += 4 * warps_rem) {
          const uint4* s0 = reinterpret_cast<const uint4*>(sRemAddr[idx]) + lane + 128;
          const uint4* s1 = reinterpret_cast<const uint4*>(sRemAddr[idx + warps_rem]) + lane + 128;
          const uint4* s2 = reinterpret_cast<const uint4*>(sRemAddr[idx + 2 * warps_rem]) + lane + 128;
          const uint4* s3 = reinterpret_cast<const uint4*>(sRemAddr[idx + 3 * warps_rem]) + lane + 128;
          uint4* d0 = dst_mb + static_cast<int>(sRemRow[idx]) * pitch_v4 + lane + 128;
          uint4* d1 = dst_mb + static_cast<int>(sRemRow[idx + warps_rem]) * pitch_v4 + lane + 128;
          uint4* d2 = dst_mb + static_cast<int>(sRemRow[idx + 2 * warps_rem]) * pitch_v4 + lane + 128;
          uint4* d3 = dst_mb + static_cast<int>(sRemRow[idx + 3 * warps_rem]) * pitch_v4 + lane + 128;
          uint4 v0 = __ppu_remote_load_bulk_b32x4(s0), v1 = __ppu_remote_load_bulk_b32x4(s1);
          uint4 v2 = __ppu_remote_load_bulk_b32x4(s2), v3 = __ppu_remote_load_bulk_b32x4(s3);
          __ppu_global_stbl_bulk_b32x4(d0, v0); __ppu_global_stbl_bulk_b32x4(d1, v1);
          __ppu_global_stbl_bulk_b32x4(d2, v2); __ppu_global_stbl_bulk_b32x4(d3, v3);
        }
        for (; idx < n_rem; idx += warps_rem) {
          const uint4* s0 = reinterpret_cast<const uint4*>(sRemAddr[idx]) + lane + 128;
          uint4* d0 = dst_mb + static_cast<int>(sRemRow[idx]) * pitch_v4 + lane + 128;
          uint4 v0 = __ppu_remote_load_bulk_b32x4(s0);
          __ppu_global_stbl_bulk_b32x4(d0, v0);
        }
      } else {
        const int lw = warp - warps_rem;
        int idx = lw;
        for (; idx + 3 * warps_loc < n_loc; idx += 4 * warps_loc) {
          const uint4* s0 = reinterpret_cast<const uint4*>(sLocAddr[idx]) + lane + 128;
          const uint4* s1 = reinterpret_cast<const uint4*>(sLocAddr[idx + warps_loc]) + lane + 128;
          const uint4* s2 = reinterpret_cast<const uint4*>(sLocAddr[idx + 2 * warps_loc]) + lane + 128;
          const uint4* s3 = reinterpret_cast<const uint4*>(sLocAddr[idx + 3 * warps_loc]) + lane + 128;
          uint4* d0 = dst_mb + static_cast<int>(sLocRow[idx]) * pitch_v4 + lane + 128;
          uint4* d1 = dst_mb + static_cast<int>(sLocRow[idx + warps_loc]) * pitch_v4 + lane + 128;
          uint4* d2 = dst_mb + static_cast<int>(sLocRow[idx + 2 * warps_loc]) * pitch_v4 + lane + 128;
          uint4* d3 = dst_mb + static_cast<int>(sLocRow[idx + 3 * warps_loc]) * pitch_v4 + lane + 128;
          uint4 v0 = __ppu_global_ldbl_bulk_b32x4(s0), v1 = __ppu_global_ldbl_bulk_b32x4(s1);
          uint4 v2 = __ppu_global_ldbl_bulk_b32x4(s2), v3 = __ppu_global_ldbl_bulk_b32x4(s3);
          __ppu_global_stbl_bulk_b32x4(d0, v0); __ppu_global_stbl_bulk_b32x4(d1, v1);
          __ppu_global_stbl_bulk_b32x4(d2, v2); __ppu_global_stbl_bulk_b32x4(d3, v3);
        }
        for (; idx < n_loc; idx += warps_loc) {
          const uint4* s0 = reinterpret_cast<const uint4*>(sLocAddr[idx]) + lane + 128;
          uint4* d0 = dst_mb + static_cast<int>(sLocRow[idx]) * pitch_v4 + lane + 128;
          uint4 v0 = __ppu_global_ldbl_bulk_b32x4(s0);
          __ppu_global_stbl_bulk_b32x4(d0, v0);
        }
      }
      __syncwarp();
      if (lane == 0) __ppu_threadfence_uncache();
      __ppu_barrier_sync(0, 512, 1);
      if (tid == 0) __stbl(copy_ready + mb, (gen << 3) | 2u);
    }
    if (cta_id == 0 && tid == 0) reinterpret_cast<unsigned long long*>(own_base + 64)[3] = clock64();
    if (tid == 0) {
      unsigned int done_g;
      while (true) {
        asm volatile("ppu.ld.acquire.gpu.global.b32 %0, [%1];"
                     : "=r"(done_g) : "l"(ctrl + 8) : "memory");
        if (done_g == gen) break;
        // Cache-bypassing hints never authorize entry. Recheck with acquire
        // even if none of these reads observes the published generation.
        #pragma unroll 1
        for (int poll = 0; poll < 4; ++poll) {
          asm volatile("ppu.ld.global.bl.b32 %0, [%1];"
                       : "=r"(done_g) : "l"(ctrl + 8) : "memory");
          if (done_g == gen) break;
        }
      }
    }
    __syncthreads();
  } else {
    const int comp_id = cta_id - 3;
    const int n_comp = num_ctas - 3;
    uint4* tasks_l1 = reinterpret_cast<uint4*>(tasks_l1_ptr);
    uint4* tasks_l2 = reinterpret_cast<uint4*>(tasks_l2_ptr);
    (void)tasks_l2;
    if (comp_id == 0 && tid == 0) {
      __stbl(ctrl + 0, 0u);
      __stbl(ctrl + 1, static_cast<unsigned int>(total_mbs * n_blks_l1));
      __stbl(ctrl + 2, 0u);
      __stbl(ctrl + 3, static_cast<unsigned int>(total_mbs * n_blks_l2));
      __stbl(ctrl + 6, static_cast<unsigned int>(total_mbs));
      __stbl(ctrl + 9, 0u);
      __stbl(ctrl + 10, 0u);
    }

    unsigned int* src_info = reinterpret_cast<unsigned int*>(src_info_ptr);
    unsigned short* l1_sf = reinterpret_cast<unsigned short*>(l1sf_ptr);
    unsigned int* sInfo = reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned char*>(smem_ptr) + 20608);
    unsigned short* sSF_tmp = reinterpret_cast<unsigned short*>(reinterpret_cast<unsigned char*>(smem_ptr) + 21632);

    for (int i = comp_id; i < n_act; i += n_comp) {
      const unsigned int le = static_cast<unsigned int>(sSortE[i]);
      const int c = sSortC[i];
      const int mb0 = sMbOff[i];
      const int n_m = sMbOff[i + 1] - mb0;
      const int n_full = ((c) >> bm_shift);
      const int t1_base = mb0 * n_blks_l1;
      const int n_t1 = n_m * n_blks_l1;
      const int g1_tasks = 12 * n_blks_l1;
      for (int k = tid; k < n_t1; k += bdim) {
        int p, nb;
        if (n_m == 1) {
          p = 0; nb = k;
        } else {
          int grp = k / g1_tasks;
          int rem = k - grp * g1_tasks;
          int g_mb0 = grp * 12;
          int g_sz = n_m - g_mb0; if (g_sz > 12) g_sz = 12;

          if (g_sz < 4) {
            nb = rem / g_sz;
            p = g_mb0 + (rem - nb * g_sz);
          } else {
            const int area = 2 * g_sz;
            const int n_start = (rem / area) * 2;
            const int local_task = rem % area;
            const int span = min(2, n_blks_l1 - n_start);
            nb = n_start + local_task % span;
            p = g_mb0 + local_task / span;
          }
        }
        int ms = ((p) << bm_shift);
        int ma = c - ms; if (ma > bm) ma = bm;
        unsigned int ty = (static_cast<unsigned int>(ms) << 16) | static_cast<unsigned int>(ma);
        tasks_l1[t1_base + k] = make_uint4(le, ty, static_cast<unsigned int>(nb), static_cast<unsigned int>(mb0 + p));
      }

      const int t2_base = mb0 * n_blks_l2;
      const int n_t2 = n_m * n_blks_l2;
      const int g2_l2_tasks = 16 * n_blks_l2;
      for (int k = tid; k < n_t2; k += bdim) {
        int nb, p;
        if (n_m == 1) {
          p = 0; nb = k;
        } else {
          int grp = k / g2_l2_tasks;
          int rem = k - grp * g2_l2_tasks;
          int g_mb0 = grp * 16;
          int g_sz = n_m - g_mb0; if (g_sz > 16) g_sz = 16;

          if (g_sz < 4) {
            nb = rem / g_sz;
            p = g_mb0 + (rem - nb * g_sz);
          } else {
            const int area = 2 * g_sz;
            const int n_start = (rem / area) * 2;
            const int local_task = rem % area;
            const int span = min(2, n_blks_l2 - n_start);
            nb = n_start + local_task % span;
            p = g_mb0 + local_task / span;
          }
        }
        int p_perm = perm_full_mb(p, n_full, ep_size);
        int ms = ((p_perm) << bm_shift);
        int ma = c - ms; if (ma > bm) ma = bm;
        unsigned int ty = (static_cast<unsigned int>(ms) << 16) | static_cast<unsigned int>(ma);
        tasks_l2[t2_base + k] = make_uint4(le, ty, static_cast<unsigned int>(nb), static_cast<unsigned int>(mb0 + p_perm));
      }

    }

    const int H_sf16 = hidden >> 6;
    const int bm_u4 = 256 >> 3;
    int mb_exp = 0;
    const bool shard_p0b = false && (total_mbs > 0) && (total_mbs * 2 <= n_comp);
    const int p0b_g = shard_p0b ? (comp_id / total_mbs) : 0;
    const int p0b_mb_start = shard_p0b ? (comp_id - p0b_g * total_mbs) : (n_comp - 1 - comp_id);
    for (int mb = p0b_mb_start; mb < total_mbs; mb += n_comp) {
      while (mb_exp + 1 < n_act && mb >= sMbOff[mb_exp + 1]) ++mb_exp;
      const int le = sSortE[mb_exp];
      const int c = sSortC[mb_exp];
      const int p_in_e = mb - sMbOff[mb_exp];
      const int ms = ((p_in_e) << bm_shift);
      int ma = c - ms; if (ma > bm) ma = bm;
      const int ma_ceil8 = (ma + 7) & ~7;
      const int bm_u4_act = ma_ceil8 >> 3;
      const int p0b_groups = shard_p0b ? ((n_comp - 1 - mb) / total_mbs + 1) : 1;
      const int u4_start = shard_p0b ? ((bm_u4_act * p0b_g) / p0b_groups) : 0;
      const int u4_end = shard_p0b ? ((bm_u4_act * (p0b_g + 1)) / p0b_groups) : bm_u4_act;
      const int r8_start = u4_start << 3;
      const int r8_end = u4_end << 3;
      const int r_start = (r8_start < ma) ? r8_start : ma;
      const int r_end = (r8_end < ma) ? r8_end : ma;
      const int* rp = sRankPref + le * ep_size;
      const int skip = end_prefix && le >= logical_local ? split_cut(le) : 0;
      const int ge=le<logical_local?my_rank*logical_local+le:__ldbl(saved+le-logical_local);
      const int home=ge/logical_local,logical_le=ge%logical_local;
      const auto home_base=home==my_rank?own_base:get_peer_base(home);
      const auto* home_tok=reinterpret_cast<const unsigned*>(home_base+tok_p_off);
      const auto* home_sf=reinterpret_cast<const unsigned short*>(home_base+sf_p_off);

      {
        unsigned int* dst_info = src_info + static_cast<long long>(mb) * 256;
        for (int r = r_start + tid; r < r_end; r += bdim) {
          const int row_in_exp = ms + r + skip;
          int prev;
          const int sr = physical_source(find_source_rank(rp, row_in_exp, prev));
          const int pos = row_in_exp - prev;
          const long long tidx = (static_cast<long long>(logical_le) * ep_size + sr) * raw_stride + pos;
          const unsigned int ts = __ldbl(home_tok + tidx);
          const unsigned int info = (((ts >> 5) & 0x1fffffu) << 11) | (static_cast<unsigned int>(sr) << 5) | (ts & 31u);
          dst_info[r] = info;
          sInfo[r] = info;
        }
        __syncthreads();

        if (H_sf16 == 80 && u4_start < u4_end) {
          const int r_sub = lane / 10;
          const int col16 = lane - r_sub * 10;
          const int r_step = 16 * 3;
          for (int r_base = r8_start + warp * 3; r_base < r8_end; r_base += r_step) {
            const int r = r_base + r_sub;
            if (lane < 30 && r < r8_end) {
              unsigned int* s_row32 = reinterpret_cast<unsigned int*>(sSF_tmp + r * 82);
              uint4 v;
              if (r < ma) {
                const unsigned int info = sInfo[r];
                const int sr = static_cast<int>((info >> 5) & 63u);
                const int stok = static_cast<int>(info >> 11);
                v = __ldbl(reinterpret_cast<const uint4*>(home_sf + (static_cast<long long>(sr) * raw_stride + stok) * 80) + col16);
              } else {
                v = make_uint4(0u, 0u, 0u, 0u);
              }
              s_row32[col16 * 4 + 0] = v.x;
              s_row32[col16 * 4 + 1] = v.y;
              s_row32[col16 * 4 + 2] = v.z;
              s_row32[col16 * 4 + 3] = v.w;
            }
          }
          __syncthreads();
          uint4* dst_u4 = reinterpret_cast<uint4*>(l1_sf + static_cast<long long>(mb) * 80 * 256);
          const int n_my_u4 = u4_end - u4_start;
          const int total_u4 = 80 * n_my_u4;
          for (int idx = tid; idx < total_u4; idx += bdim) {
            const int dk = idx / n_my_u4;
            const int r8 = u4_start + (idx - dk * n_my_u4);
            const int r0 = r8 << 3;
            unsigned int w0 = static_cast<unsigned int>(sSF_tmp[(r0 + 0) * 82 + dk]) | (static_cast<unsigned int>(sSF_tmp[(r0 + 1) * 82 + dk]) << 16);
            unsigned int w1 = static_cast<unsigned int>(sSF_tmp[(r0 + 2) * 82 + dk]) | (static_cast<unsigned int>(sSF_tmp[(r0 + 3) * 82 + dk]) << 16);
            unsigned int w2 = static_cast<unsigned int>(sSF_tmp[(r0 + 4) * 82 + dk]) | (static_cast<unsigned int>(sSF_tmp[(r0 + 5) * 82 + dk]) << 16);
            unsigned int w3 = static_cast<unsigned int>(sSF_tmp[(r0 + 6) * 82 + dk]) | (static_cast<unsigned int>(sSF_tmp[(r0 + 7) * 82 + dk]) << 16);
            dst_u4[dk * bm_u4 + r8] = make_uint4(w0, w1, w2, w3);
          }
        }
      }
      if (mb + n_comp < total_mbs) __syncthreads();
    }

  __syncwarp();
  if ((threadIdx.x & 31u) == 0u) {
    asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    constexpr unsigned int kFinishTag = 0x80000000u;
    unsigned int* counter = ctrl + 5;
    const unsigned int n_comp = static_cast<unsigned int>(num_ctas - 3);
    unsigned int add_val = (cta_id == 3) ? (kFinishTag - (n_comp - 1u)) : 1u;
    unsigned int old_val;
    asm volatile("ppu.atom.add.release.gpu.global.u32 %0, [%1], %2;"
                 : "=r"(old_val) : "l"(counter), "r"(add_val) : "memory");
    unsigned int new_val;
    do {
      asm volatile("ppu.ld.acquire.gpu.global.b32 %0, [%1];"
                   : "=r"(new_val) : "l"(counter) : "memory");
    } while (((new_val ^ old_val) & kFinishTag) == 0u);
    if (cta_id == 3) {
      // Publish this generation's task tables to the copy CTAs joining compute.
      asm volatile("ppu.st.release.gpu.global.b32 [%0], %1;"
                   :: "l"(ctrl + 8), "r"(gen) : "memory");
    }
  }
  __syncthreads();

  }

    if (moving && __ldbl((const unsigned*)(own_base + 10064)) &&
        cta_id % 6 == 0) {
      const int sender=cta_id/6,senders=(num_ctas+5)/6;
      auto transfer=[&](const void* vec,unsigned long long dst,long long bytes,int le,int slot){
        const uint4* src=(const uint4*)((const unsigned char*)vec+bytes*le);
        uint4* out=(uint4*)(dst+bytes*slot);
        for(long long j=sender*bdim+tid;j<bytes/16;j+=senders*bdim){
          uint4 v=__ppu_global_ldbl_bulk_b32x4(src+j);
          __ppu_remote_store_bulk_volatile_b32x4((volatile void*)(out+j),v);
        }
      };
      const long long wb=(long long)hidden*inter;
      for(int le=0;le<logical_local;le++){
        int w=__ldbl(exports+le);
        if(w<0)continue;
        int slot=w%8;
        auto to=get_peer_base(w/8)+((off_scatter + 2ll * raw_stride * hidden * topk * 2ll + 511ll) & ~511ll)+2048;
        to+=wb*8;
        to+=(wb/16)*8;
        transfer(w2_ptr,to,wb/2,le,slot);to+=(wb/2)*8;
        transfer(w2sf_ptr,to,wb/32,le,slot);
      }

      __syncwarp();if(!lane){__ppu_wait_remote_vstcnt(0);__ppu_threadfence_system_uncache();}
      __syncthreads();
      if(!tid){
        unsigned done=atomicAdd((unsigned*)(own_base+11264),1u)+1u;
        if(done==(unsigned)senders){
          unsigned targets = __ldbl((const unsigned*)(own_base + 10064));
          while(targets){
            int dst=__ffs((int)targets)-1;targets&=targets-1;
            __stbl((unsigned*)(get_peer_base(first+dst)+11392)+my_rank,gen);
          }
          __ppu_threadfence_system_uncache();
        }
      }
      __syncthreads();
    }


  unsigned char* sA = reinterpret_cast<unsigned char*>(smem_ptr);
  unsigned char* sB = sA + 98304;
  unsigned short* sSFA = reinterpret_cast<unsigned short*>(sB + 98304);
  unsigned short* sSFB = reinterpret_cast<unsigned short*>(reinterpret_cast<unsigned char*>(sSFA) + 6528);
  const unsigned int sA_sm = static_cast<unsigned int>(__cvta_generic_to_shared(sA));
  const unsigned int sB_sm = static_cast<unsigned int>(__cvta_generic_to_shared(sB));
  const unsigned int sSFA_sm = static_cast<unsigned int>(__cvta_generic_to_shared(sSFA));
  const unsigned int sSFB_sm = static_cast<unsigned int>(__cvta_generic_to_shared(sSFB));
  const unsigned int sb_base_16b = (sB_sm >> 4) + static_cast<unsigned int>(wn * 512);
  const int lane_sfa_off = (lane < 8) ? (((lane >> 1) * 16) + ((lane & 1) * 8)) : 0;
  const int sfb_base_off = wn * 272 + ((lane < 8) ? (((lane >> 1) * 16) + ((lane & 1) * 8)) : 0);
  const unsigned int ssfb_base_b = sSFB_sm + static_cast<unsigned int>(sfb_base_off * 2);


  {
    constexpr int phase = 0;
    const unsigned int total_tasks = __ldcg(ctrl + 1);
    const uint4* tasks = reinterpret_cast<const uint4*>(tasks_l1_ptr);
    const unsigned char* A_all = reinterpret_cast<const unsigned char*>(l1acts_ptr);
    const unsigned short* ASF_all = reinterpret_cast<const unsigned short*>(l1sf_ptr);
    const unsigned char* W_all = reinterpret_cast<const unsigned char*>(w1_ptr);
    const unsigned short* WSF_all = reinterpret_cast<const unsigned short*>(w1sf_ptr);
    const int K_dim = hidden;
    const int N_dim = inter * 2;
    const int K_half = K_dim >> 1;
    const int K_b16 = K_dim >> 2;
    const int K_sf16 = K_dim >> 6;
    const int k_tiles = K_half >> 7;
    const long long w_exp_stride = static_cast<long long>(N_dim) * K_half;
    const long long wsf_exp_stride = static_cast<long long>(K_sf16) * N_dim;
    const int original_local=num_experts/ep_size;
    const unsigned long long w1bytes=(long long)hidden*inter,s1bytes=w1bytes/16;
    const unsigned long long w2bytes=w1bytes/2,s2bytes=w1bytes/32;
    const unsigned long long aux=own_base+((off_scatter + 2ll * raw_stride * hidden * topk * 2ll + 511ll) & ~511ll)+2048;
    auto weight_bank=[&](int e){
      if(!borrowed || e<original_local) return W_all+(long long)e*w_exp_stride;

      auto addr=aux;
      return reinterpret_cast<const unsigned char*>(addr)+(long long)(e-original_local)*w_exp_stride;
    };
    auto scale_bank=[&](int e){
      if(!borrowed || e<original_local) return WSF_all+(long long)e*wsf_exp_stride;
      auto addr=aux+8*w1bytes;
      return reinterpret_cast<const unsigned short*>(addr)+(long long)(e-original_local)*wsf_exp_stride;
    };
    const unsigned long long row_sa = static_cast<unsigned long long>(K_half);
    const unsigned long long row_sb = static_cast<unsigned long long>(K_half);
    const unsigned long long pln_sb = row_sb * static_cast<unsigned long long>(N_dim);
    const unsigned long long row_sfa = static_cast<unsigned long long>(256) * 2ull;
    const unsigned long long pln_sfa = row_sfa * static_cast<unsigned long long>(K_sf16);
    const unsigned long long row_sfb = static_cast<unsigned long long>(N_dim) * 2ull;
    const unsigned long long pln_sfb = row_sfb * static_cast<unsigned long long>(K_sf16);
    const unsigned int want1_flag = (gen << 3) | 1u;
    const unsigned int want2_flag = (gen << 3) | 2u;

    auto issue_stage = [&](int kt_i, int stg_i,
                           const unsigned char* w_ptr_i, const unsigned short* wsf_ptr_i,
                           const unsigned char* a_ptr_i, const unsigned short* asf_ptr_i,
                           int ma_i, int n0_i, unsigned long long pln_sa_i,
                           bool wait1_i, bool wait2_i, int gmb_i) {

        if (warp < 8 && lane == 0) {
          if (warp < 2) {
            const int b_half = warp;
            unsigned int sm = sB_sm + static_cast<unsigned int>(stg_i * 32768 + b_half * 16384);
            asm volatile(
                "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
                "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
                :: "r"(sm), "l"(w_ptr_i), "r"(K_b16), "r"(N_dim), "r"(1),
                   "r"(64), "r"(128), "r"(1),
                   "l"(row_sb), "l"(pln_sb),
                   "r"(kt_i * 64), "r"(n0_i + b_half * 128), "r"(0), "r"(0) : "memory");
          } else if (warp < 4) {
          if (wait1_i && kt_i == 0) {
            unsigned int obs1;
            do { asm volatile("" ::: "memory"); obs1 = __ldbl(copy_ready + gmb_i); } while ((obs1 - want1_flag) > 6u);
          }
          if (wait2_i && kt_i == 16) {
            unsigned int obs2;
            do { asm volatile("" ::: "memory"); obs2 = __ldbl(copy_ready + gmb_i); } while ((obs2 - want2_flag) > 5u);
          }
            const int a_half = warp - 2;
            if (a_half == 0 || ma_i > 128) {
              unsigned int sm = sA_sm + static_cast<unsigned int>(stg_i * 32768 + a_half * 16384);
              asm volatile(
                  "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
                  "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
                  :: "r"(sm), "l"(a_ptr_i), "r"(K_b16), "r"(ma_i), "r"(1),
                     "r"(64), "r"(128), "r"(1),
                     "l"(row_sa), "l"(pln_sa_i),
                     "r"(kt_i * 64), "r"(a_half * 128), "r"(0), "r"(0) : "memory");
            }
          } else if (warp < 6) {
            const int cm0 = (warp - 4) * 2;
            #pragma unroll
            for (int dc = 0; dc < 2; ++dc) {
              const int cm = cm0 + dc;
              if (cm < 4 && cm * 64 < ma_i) {
                unsigned int sm = sSFA_sm + static_cast<unsigned int>((stg_i * 1088 + cm * 272) * 2);
                asm volatile(
                    "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
                    "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
                    :: "r"(sm), "l"(asf_ptr_i), "r"(ma_i), "r"(K_sf16), "r"(1),
                       "r"(64), "r"(4), "r"(1),
                       "l"(row_sfa), "l"(pln_sfa),
                       "r"(cm * 64), "r"(kt_i * 4), "r"(0), "r"(0) : "memory");
              }
            }
          } else {
            const int cn0 = (warp - 6) * 2;
            #pragma unroll
            for (int dc = 0; dc < 2; ++dc) {
              const int cn = cn0 + dc;
              if (cn < 4) {
                unsigned int sm = sSFB_sm + static_cast<unsigned int>((stg_i * 1088 + cn * 272) * 2);
                asm volatile(
                    "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
                    "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
                    :: "r"(sm), "l"(wsf_ptr_i), "r"(N_dim), "r"(K_sf16), "r"(1),
                       "r"(64), "r"(4), "r"(1),
                       "l"(row_sfb), "l"(pln_sfb),
                       "r"(n0_i + cn * 64), "r"(kt_i * 4), "r"(0), "r"(0) : "memory");
              }
            }
          }
        }

    };

    int stg = 0;
    unsigned int sa_cur = 0u;
    unsigned int sb_cur = sb_base_16b;
    unsigned int ssfa_cur = 0u;
    unsigned int ssfb_cur = ssfb_base_b;

    bool pipe_hot = false;
    // Preserve the static assignment for the bulk of L2. Redistribute its last
    // three waves across CTAs to balance partially occupied expert M tiles.
    const unsigned int grid = static_cast<unsigned int>(num_ctas);
    const unsigned int waves = total_tasks / grid;
    const unsigned int tail = (waves > 5u ? waves - 3u : 2u) * grid;
    // Phase 0b has consumed sTicket[3] (sources 32..63) before the L1/L2 barrier.
    // The L2 epilogue now reuses it for the next CTA-local ticket.
    const bool schedule_tail =
        (ep_size == 4 || ep_size == 8 || ep_size == 32 || ep_size == 64) && tail < total_tasks;
    (void)schedule_tail; (void)waves; (void)tail; (void)grid;
    bool cur_stripe2_done = false;
    unsigned int cur_tid = static_cast<unsigned int>(cta_id);
    unsigned int nxt_tid = cur_tid + static_cast<unsigned int>(num_ctas);
    unsigned int nxt_stat = 2u;

    if (phase == 0) {
      if (tid == 0) {
        unsigned int t0 = atomicAdd(ctrl + 0, 2u);
        unsigned int t1 = t0 + 1u;
        sTicket[0] = t0;
        sTicket[2] = t1;
        if (t1 < total_tasks) {
          int ngmb = static_cast<int>(__ldcg(tasks + t1).w);
          unsigned int nobs = __ldbl(copy_ready + ngmb);
          sTicket[1] = ((nobs - want1_flag) <= 6u) ? (((nobs - want2_flag) <= 5u) ? 2u : 1u) : 0u;
        } else {
          sTicket[1] = 0u;
        }
      }
      __ppu_barrier_sync(0, 512, 1);
      cur_tid = sTicket[0];
      nxt_tid = sTicket[2];
      nxt_stat = sTicket[1];
    }

    // Task descriptors are published before the compute CTAs enter this loop.
    // Keep the prefetched descriptor even when its activation tile is still pending.
    uint4 current_task;
    if (cur_tid < total_tasks) current_task = tasks[cur_tid];
    uint4 queued_task = make_uint4(0, 0, 0, 0); if (nxt_tid < total_tasks) queued_task = tasks[nxt_tid];
    #pragma clang loop licm(disable)
    while (cur_tid < total_tasks) {
      const uint4 task = current_task;
      const int e = static_cast<int>(task.x);
      const int m_active = static_cast<int>(task.y & 0xffffu);
      const int n_block = static_cast<int>(task.z);
      const int global_mb = static_cast<int>(task.w);
      const int n0 = n_block * 256;
      const bool is_quarter_m = false;
      const bool is_half_m = false;

      const int wm_eff = is_quarter_m ? 16 : (is_half_m ? 32 : 64);
      const int row0_eff = wm * wm_eff;
      const unsigned int sa_base_cur = (sA_sm >> 4) + static_cast<unsigned int>(row0_eff * 8);
      const unsigned int ssfa_base_cur =
          sSFA_sm + static_cast<unsigned int>(((row0_eff >> 6) * 272 + (row0_eff & 63) + lane_sfa_off) * 2);
      const bool need_wait1 = (phase == 0) && (!pipe_hot);
      const bool need_wait2 = (phase == 0) && (need_wait1 || !cur_stripe2_done);

      const unsigned char* w_e = weight_bank(e);
      const unsigned short* wsf_e = scale_bank(e);
      const unsigned char* a_base = A_all + static_cast<long long>(global_mb) * 256 * K_half;
      const unsigned short* asf_base = ASF_all + static_cast<long long>(global_mb) * K_sf16 * 256;
      const unsigned long long pln_sa = row_sa * static_cast<unsigned long long>(m_active);

      const bool overlap_next = (nxt_tid < total_tasks) && (k_tiles >= 3) && (phase == 1 || nxt_stat != 0u);
      const unsigned char* nxt_w_e = w_e;
      const unsigned short* nxt_wsf_e = wsf_e;
      const unsigned char* nxt_a_base = a_base;
      const unsigned short* nxt_asf_base = asf_base;
      int nxt_m_active = m_active;
      int nxt_n0 = n0;
      unsigned long long nxt_pln_sa = pln_sa;
      current_task = queued_task;
      if (overlap_next) {
        const uint4 nt = current_task;
        const int ne = static_cast<int>(nt.x);
        nxt_m_active = static_cast<int>(nt.y & 0xffffu);
        nxt_n0 = static_cast<int>(nt.z) * 256;
        const int ngmb = static_cast<int>(nt.w);
        nxt_w_e = weight_bank(ne);
        nxt_wsf_e = scale_bank(ne);
        nxt_a_base = A_all + static_cast<long long>(ngmb) * 256 * K_half;
        nxt_asf_base = ASF_all + static_cast<long long>(ngmb) * K_sf16 * 256;
        nxt_pln_sa = row_sa * static_cast<unsigned long long>(nxt_m_active);
      }



      float c_0_0[8];
      float c_0_1[8];
      float c_0_2[8];
      float c_0_3[8];
      float c_1_0[8];
      float c_1_1[8];
      float c_1_2[8];
      float c_1_3[8];
      float c_2_0[8];
      float c_2_1[8];
      float c_2_2[8];
      float c_2_3[8];
      float c_3_0[8];
      float c_3_1[8];
      float c_3_2[8];
      float c_3_3[8];
      unsigned int a0_0_0, a0_0_1, a0_0_2, a0_0_3;
      unsigned int a0_1_0, a0_1_1, a0_1_2, a0_1_3;
      unsigned int a0_2_0, a0_2_1, a0_2_2, a0_2_3;
      unsigned int a0_3_0, a0_3_1, a0_3_2, a0_3_3;
      unsigned int b0_0_0, b0_0_1, b0_0_2, b0_0_3;
      unsigned int b0_1_0, b0_1_1, b0_1_2, b0_1_3;
      unsigned int b0_2_0, b0_2_1, b0_2_2, b0_2_3;
      unsigned int b0_3_0, b0_3_1, b0_3_2, b0_3_3;
      unsigned int a1_0_0, a1_0_1, a1_0_2, a1_0_3;
      unsigned int a1_1_0, a1_1_1, a1_1_2, a1_1_3;
      unsigned int a1_2_0, a1_2_1, a1_2_2, a1_2_3;
      unsigned int a1_3_0, a1_3_1, a1_3_2, a1_3_3;
      unsigned int b1_0_0, b1_0_1, b1_0_2, b1_0_3;
      unsigned int b1_1_0, b1_1_1, b1_1_2, b1_1_3;
      unsigned int b1_2_0, b1_2_1, b1_2_2, b1_2_3;
      unsigned int b1_3_0, b1_3_1, b1_3_2, b1_3_3;
      unsigned int rSFA_0, rSFA_1;
      unsigned int rSFB_0, rSFB_1;



      if (!pipe_hot) {
        stg = 0;
        sa_cur = sa_base_cur;
        sb_cur = sb_base_16b;
        ssfa_cur = ssfa_base_cur;
        ssfb_cur = ssfb_base_b;
        #pragma unroll
        for (int stg_p = 0; stg_p < 3; ++stg_p) {
          if (stg_p < k_tiles) issue_stage(stg_p, stg_p, w_e, wsf_e, a_base, asf_base, m_active, n0, pln_sa, need_wait1, false, global_mb);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __ppu_barrier_sync(0, 512, 1);
      } else {
        sa_cur = sa_base_cur + static_cast<unsigned int>(stg * 2048);
        ssfa_cur = ssfa_base_cur + static_cast<unsigned int>(stg * 2176);
      }

            if (k_tiles == 0) {
                      c_0_0[0]=0.f; c_0_0[1]=0.f; c_0_0[2]=0.f; c_0_0[3]=0.f; c_0_0[4]=0.f; c_0_0[5]=0.f; c_0_0[6]=0.f; c_0_0[7]=0.f;
      c_0_1[0]=0.f; c_0_1[1]=0.f; c_0_1[2]=0.f; c_0_1[3]=0.f; c_0_1[4]=0.f; c_0_1[5]=0.f; c_0_1[6]=0.f; c_0_1[7]=0.f;
      c_0_2[0]=0.f; c_0_2[1]=0.f; c_0_2[2]=0.f; c_0_2[3]=0.f; c_0_2[4]=0.f; c_0_2[5]=0.f; c_0_2[6]=0.f; c_0_2[7]=0.f;
      c_0_3[0]=0.f; c_0_3[1]=0.f; c_0_3[2]=0.f; c_0_3[3]=0.f; c_0_3[4]=0.f; c_0_3[5]=0.f; c_0_3[6]=0.f; c_0_3[7]=0.f;
      c_1_0[0]=0.f; c_1_0[1]=0.f; c_1_0[2]=0.f; c_1_0[3]=0.f; c_1_0[4]=0.f; c_1_0[5]=0.f; c_1_0[6]=0.f; c_1_0[7]=0.f;
      c_1_1[0]=0.f; c_1_1[1]=0.f; c_1_1[2]=0.f; c_1_1[3]=0.f; c_1_1[4]=0.f; c_1_1[5]=0.f; c_1_1[6]=0.f; c_1_1[7]=0.f;
      c_1_2[0]=0.f; c_1_2[1]=0.f; c_1_2[2]=0.f; c_1_2[3]=0.f; c_1_2[4]=0.f; c_1_2[5]=0.f; c_1_2[6]=0.f; c_1_2[7]=0.f;
      c_1_3[0]=0.f; c_1_3[1]=0.f; c_1_3[2]=0.f; c_1_3[3]=0.f; c_1_3[4]=0.f; c_1_3[5]=0.f; c_1_3[6]=0.f; c_1_3[7]=0.f;
      c_2_0[0]=0.f; c_2_0[1]=0.f; c_2_0[2]=0.f; c_2_0[3]=0.f; c_2_0[4]=0.f; c_2_0[5]=0.f; c_2_0[6]=0.f; c_2_0[7]=0.f;
      c_2_1[0]=0.f; c_2_1[1]=0.f; c_2_1[2]=0.f; c_2_1[3]=0.f; c_2_1[4]=0.f; c_2_1[5]=0.f; c_2_1[6]=0.f; c_2_1[7]=0.f;
      c_2_2[0]=0.f; c_2_2[1]=0.f; c_2_2[2]=0.f; c_2_2[3]=0.f; c_2_2[4]=0.f; c_2_2[5]=0.f; c_2_2[6]=0.f; c_2_2[7]=0.f;
      c_2_3[0]=0.f; c_2_3[1]=0.f; c_2_3[2]=0.f; c_2_3[3]=0.f; c_2_3[4]=0.f; c_2_3[5]=0.f; c_2_3[6]=0.f; c_2_3[7]=0.f;
      c_3_0[0]=0.f; c_3_0[1]=0.f; c_3_0[2]=0.f; c_3_0[3]=0.f; c_3_0[4]=0.f; c_3_0[5]=0.f; c_3_0[6]=0.f; c_3_0[7]=0.f;
      c_3_1[0]=0.f; c_3_1[1]=0.f; c_3_1[2]=0.f; c_3_1[3]=0.f; c_3_1[4]=0.f; c_3_1[5]=0.f; c_3_1[6]=0.f; c_3_1[7]=0.f;
      c_3_2[0]=0.f; c_3_2[1]=0.f; c_3_2[2]=0.f; c_3_2[3]=0.f; c_3_2[4]=0.f; c_3_2[5]=0.f; c_3_2[6]=0.f; c_3_2[7]=0.f;
      c_3_3[0]=0.f; c_3_3[1]=0.f; c_3_3[2]=0.f; c_3_3[3]=0.f; c_3_3[4]=0.f; c_3_3[5]=0.f; c_3_3[6]=0.f; c_3_3[7]=0.f;
            } else {
                        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 0u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 128u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 256u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 384u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 0u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 128u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_2_0), "=r"(a0_2_1), "=r"(a0_2_2), "=r"(a0_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 256u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_3_0), "=r"(a0_3_1), "=r"(a0_3_2), "=r"(a0_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 384u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 0u) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 0u) : "memory");
                        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 0, 0;" : "=&f"(c_0_0[0]),"=&f"(c_0_0[1]),"=&f"(c_0_0[2]),"=&f"(c_0_0[3]),"=&f"(c_0_0[4]),"=&f"(c_0_0[5]),"=&f"(c_0_0[6]),"=&f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 0, 0;" : "=&f"(c_1_0[0]),"=&f"(c_1_0[1]),"=&f"(c_1_0[2]),"=&f"(c_1_0[3]),"=&f"(c_1_0[4]),"=&f"(c_1_0[5]),"=&f"(c_1_0[6]),"=&f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 0, 0;" : "=&f"(c_2_0[0]),"=&f"(c_2_0[1]),"=&f"(c_2_0[2]),"=&f"(c_2_0[3]),"=&f"(c_2_0[4]),"=&f"(c_2_0[5]),"=&f"(c_2_0[6]),"=&f"(c_2_0[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 3, 0, 0;" : "=&f"(c_3_0[0]),"=&f"(c_3_0[1]),"=&f"(c_3_0[2]),"=&f"(c_3_0[3]),"=&f"(c_3_0[4]),"=&f"(c_3_0[5]),"=&f"(c_3_0[6]),"=&f"(c_3_0[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 3, 1, 0;" : "=&f"(c_3_1[0]),"=&f"(c_3_1[1]),"=&f"(c_3_1[2]),"=&f"(c_3_1[3]),"=&f"(c_3_1[4]),"=&f"(c_3_1[5]),"=&f"(c_3_1[6]),"=&f"(c_3_1[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 2u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 1, 0;" : "=&f"(c_2_1[0]),"=&f"(c_2_1[1]),"=&f"(c_2_1[2]),"=&f"(c_2_1[3]),"=&f"(c_2_1[4]),"=&f"(c_2_1[5]),"=&f"(c_2_1[6]),"=&f"(c_2_1[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 130u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 1, 0;" : "=&f"(c_1_1[0]),"=&f"(c_1_1[1]),"=&f"(c_1_1[2]),"=&f"(c_1_1[3]),"=&f"(c_1_1[4]),"=&f"(c_1_1[5]),"=&f"(c_1_1[6]),"=&f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 258u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 1, 0;" : "=&f"(c_0_1[0]),"=&f"(c_0_1[1]),"=&f"(c_0_1[2]),"=&f"(c_0_1[3]),"=&f"(c_0_1[4]),"=&f"(c_0_1[5]),"=&f"(c_0_1[6]),"=&f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 386u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 2, 0;" : "=&f"(c_0_2[0]),"=&f"(c_0_2[1]),"=&f"(c_0_2[2]),"=&f"(c_0_2[3]),"=&f"(c_0_2[4]),"=&f"(c_0_2[5]),"=&f"(c_0_2[6]),"=&f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 2u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 2, 0;" : "=&f"(c_1_2[0]),"=&f"(c_1_2[1]),"=&f"(c_1_2[2]),"=&f"(c_1_2[3]),"=&f"(c_1_2[4]),"=&f"(c_1_2[5]),"=&f"(c_1_2[6]),"=&f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 130u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 2, 0;" : "=&f"(c_2_2[0]),"=&f"(c_2_2[1]),"=&f"(c_2_2[2]),"=&f"(c_2_2[3]),"=&f"(c_2_2[4]),"=&f"(c_2_2[5]),"=&f"(c_2_2[6]),"=&f"(c_2_2[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_2_0), "=r"(a1_2_1), "=r"(a1_2_2), "=r"(a1_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 258u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 3, 2, 0;" : "=&f"(c_3_2[0]),"=&f"(c_3_2[1]),"=&f"(c_3_2[2]),"=&f"(c_3_2[3]),"=&f"(c_3_2[4]),"=&f"(c_3_2[5]),"=&f"(c_3_2[6]),"=&f"(c_3_2[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_3_0), "=r"(a1_3_1), "=r"(a1_3_2), "=r"(a1_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 386u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 3, 3, 0;" : "=&f"(c_3_3[0]),"=&f"(c_3_3[1]),"=&f"(c_3_3[2]),"=&f"(c_3_3[3]),"=&f"(c_3_3[4]),"=&f"(c_3_3[5]),"=&f"(c_3_3[6]),"=&f"(c_3_3[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 3, 0;" : "=&f"(c_2_3[0]),"=&f"(c_2_3[1]),"=&f"(c_2_3[2]),"=&f"(c_2_3[3]),"=&f"(c_2_3[4]),"=&f"(c_2_3[5]),"=&f"(c_2_3[6]),"=&f"(c_2_3[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 3, 0;" : "=&f"(c_1_3[0]),"=&f"(c_1_3[1]),"=&f"(c_1_3[2]),"=&f"(c_1_3[3]),"=&f"(c_1_3[4]),"=&f"(c_1_3[5]),"=&f"(c_1_3[6]),"=&f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 3, 0;" : "=&f"(c_0_3[0]),"=&f"(c_0_3[1]),"=&f"(c_0_3[2]),"=&f"(c_0_3[3]),"=&f"(c_0_3[4]),"=&f"(c_0_3[5]),"=&f"(c_0_3[6]),"=&f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
                #pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                            asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 0, 0;" : "+f"(c_3_0[0]),"+f"(c_3_0[1]),"+f"(c_3_0[2]),"+f"(c_3_0[3]),"+f"(c_3_0[4]),"+f"(c_3_0[5]),"+f"(c_3_0[6]),"+f"(c_3_0[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 1, 0;" : "+f"(c_3_1[0]),"+f"(c_3_1[1]),"+f"(c_3_1[2]),"+f"(c_3_1[3]),"+f"(c_3_1[4]),"+f"(c_3_1[5]),"+f"(c_3_1[6]),"+f"(c_3_1[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 4u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 132u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 260u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 388u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 4u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 132u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_2_0), "=r"(a0_2_1), "=r"(a0_2_2), "=r"(a0_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 260u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 2, 0;" : "+f"(c_3_2[0]),"+f"(c_3_2[1]),"+f"(c_3_2[2]),"+f"(c_3_2[3]),"+f"(c_3_2[4]),"+f"(c_3_2[5]),"+f"(c_3_2[6]),"+f"(c_3_2[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_3_0), "=r"(a0_3_1), "=r"(a0_3_2), "=r"(a0_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 388u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 3, 0;" : "+f"(c_3_3[0]),"+f"(c_3_3[1]),"+f"(c_3_3[2]),"+f"(c_3_3[3]),"+f"(c_3_3[4]),"+f"(c_3_3[5]),"+f"(c_3_3[6]),"+f"(c_3_3[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 256u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 256u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 0, 0;" : "+f"(c_3_0[0]),"+f"(c_3_0[1]),"+f"(c_3_0[2]),"+f"(c_3_0[3]),"+f"(c_3_0[4]),"+f"(c_3_0[5]),"+f"(c_3_0[6]),"+f"(c_3_0[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 1, 0;" : "+f"(c_3_1[0]),"+f"(c_3_1[1]),"+f"(c_3_1[2]),"+f"(c_3_1[3]),"+f"(c_3_1[4]),"+f"(c_3_1[5]),"+f"(c_3_1[6]),"+f"(c_3_1[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 6u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 134u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 262u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 390u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 6u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 134u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_2_0), "=r"(a1_2_1), "=r"(a1_2_2), "=r"(a1_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 262u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 2, 0;" : "+f"(c_3_2[0]),"+f"(c_3_2[1]),"+f"(c_3_2[2]),"+f"(c_3_2[3]),"+f"(c_3_2[4]),"+f"(c_3_2[5]),"+f"(c_3_2[6]),"+f"(c_3_2[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_3_0), "=r"(a1_3_1), "=r"(a1_3_2), "=r"(a1_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 390u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 3, 0;" : "+f"(c_3_3[0]),"+f"(c_3_3[1]),"+f"(c_3_3[2]),"+f"(c_3_3[3]),"+f"(c_3_3[4]),"+f"(c_3_3[5]),"+f"(c_3_3[6]),"+f"(c_3_3[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 384u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 384u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
                            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __ppu_barrier_sync(0, 512, 1);
        const bool is_cur_k = (kt + 3 < k_tiles);
        if (is_cur_k || overlap_next) {
          const int kt_arg = is_cur_k ? (kt + 3) : (kt + 3 - k_tiles);
          issue_stage(kt_arg, stg,
                      is_cur_k ? w_e : nxt_w_e,
                      is_cur_k ? wsf_e : nxt_wsf_e,
                      is_cur_k ? a_base : nxt_a_base,
                      is_cur_k ? asf_base : nxt_asf_base,
                      is_cur_k ? m_active : nxt_m_active,
                      is_cur_k ? n0 : nxt_n0,
                      is_cur_k ? pln_sa : nxt_pln_sa,
                      false,
                      is_cur_k ? need_wait2 : false,
                      is_cur_k ? global_mb : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (stg == 2) {
          stg = 0;
          sa_cur = sa_base_cur;
          sb_cur = sb_base_16b;
          ssfa_cur = ssfa_base_cur;
          ssfb_cur = ssfb_base_b;
        } else {
          ++stg;
          sa_cur += 2048u;
          sb_cur += 2048u;
          ssfa_cur += 2176u;
          ssfb_cur += 2176u;
        }
                            asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 0, 0;" : "+f"(c_3_0[0]),"+f"(c_3_0[1]),"+f"(c_3_0[2]),"+f"(c_3_0[3]),"+f"(c_3_0[4]),"+f"(c_3_0[5]),"+f"(c_3_0[6]),"+f"(c_3_0[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 1, 0;" : "+f"(c_3_1[0]),"+f"(c_3_1[1]),"+f"(c_3_1[2]),"+f"(c_3_1[3]),"+f"(c_3_1[4]),"+f"(c_3_1[5]),"+f"(c_3_1[6]),"+f"(c_3_1[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 0u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 128u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 256u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 384u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 0u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 128u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_2_0), "=r"(a0_2_1), "=r"(a0_2_2), "=r"(a0_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 256u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 2, 0;" : "+f"(c_3_2[0]),"+f"(c_3_2[1]),"+f"(c_3_2[2]),"+f"(c_3_2[3]),"+f"(c_3_2[4]),"+f"(c_3_2[5]),"+f"(c_3_2[6]),"+f"(c_3_2[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_3_0), "=r"(a0_3_1), "=r"(a0_3_2), "=r"(a0_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 384u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 3, 0;" : "+f"(c_3_3[0]),"+f"(c_3_3[1]),"+f"(c_3_3[2]),"+f"(c_3_3[3]),"+f"(c_3_3[4]),"+f"(c_3_3[5]),"+f"(c_3_3[6]),"+f"(c_3_3[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 0u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 0u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
                    if (kt + 1 < k_tiles) {         asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 0, 0;" : "+f"(c_3_0[0]),"+f"(c_3_0[1]),"+f"(c_3_0[2]),"+f"(c_3_0[3]),"+f"(c_3_0[4]),"+f"(c_3_0[5]),"+f"(c_3_0[6]),"+f"(c_3_0[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 1, 0;" : "+f"(c_3_1[0]),"+f"(c_3_1[1]),"+f"(c_3_1[2]),"+f"(c_3_1[3]),"+f"(c_3_1[4]),"+f"(c_3_1[5]),"+f"(c_3_1[6]),"+f"(c_3_1[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 2u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 130u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 258u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 386u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 2u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 130u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_2_0), "=r"(a1_2_1), "=r"(a1_2_2), "=r"(a1_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 258u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 2, 0;" : "+f"(c_3_2[0]),"+f"(c_3_2[1]),"+f"(c_3_2[2]),"+f"(c_3_2[3]),"+f"(c_3_2[4]),"+f"(c_3_2[5]),"+f"(c_3_2[6]),"+f"(c_3_2[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_3_0), "=r"(a1_3_1), "=r"(a1_3_2), "=r"(a1_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 386u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 3, 0;" : "+f"(c_3_3[0]),"+f"(c_3_3[1]),"+f"(c_3_3[2]),"+f"(c_3_3[3]),"+f"(c_3_3[4]),"+f"(c_3_3[5]),"+f"(c_3_3[6]),"+f"(c_3_3[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0)); }
                }
            }

      if (!overlap_next) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __ppu_barrier_sync(0, 512, 1);
      }

      {
        const int epi_m_active = m_active;
        const int epi_n_block = n_block;
        const int epi_global_mb = global_mb;
        uint4* sEpi1_fp4 = reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(smem_ptr) + 209664);
        unsigned char* sEpi1_sf = reinterpret_cast<unsigned char*>(sEpi1_fp4 + 1280);
        if (k_tiles > 0) {
        if (phase == 0 && tid == 0) {
          if (nxt_tid < total_tasks) {
            unsigned int t_aft = ((nxt_tid & 1u) == 0u) ? (nxt_tid + 1u) : atomicAdd(ctrl + 0, 2u);
            sTicket[0] = t_aft;
            if (t_aft < total_tasks) {
              const uint4 qt = __ldcg(tasks + t_aft);
              reinterpret_cast<uint4*>(sTicket + 4)[0] = qt;
              int ngmb = static_cast<int>(qt.w);
              unsigned int nobs = __ldbl(copy_ready + ngmb);
              sTicket[1] = ((nobs - want1_flag) <= 6u) ? (((nobs - want2_flag) <= 5u) ? 2u : 1u) : 0u;
            } else {
              sTicket[1] = 0u;
            }
          } else {
            sTicket[0] = total_tasks;
            sTicket[1] = 0u;
          }
        }
        }
        if (wm * 64 + 0 < epi_m_active) {
          {
            const int local_r = wm * 64 + 0 + 0 + r4;
            float g[8], u[8], sg[8];
            g[0] = c_0_0[0]; u[0] = c_0_0[1]; g[1] = c_0_0[4]; u[1] = c_0_0[5];
            g[2] = c_0_1[0]; u[2] = c_0_1[1]; g[3] = c_0_1[4]; u[3] = c_0_1[5];
            g[4] = c_0_2[0]; u[4] = c_0_2[1]; g[5] = c_0_2[4]; u[5] = c_0_2[5];
            g[6] = c_0_3[0]; u[6] = c_0_3[1]; g[7] = c_0_3[4]; u[7] = c_0_3[5];
            if (clamp_val >= 0.0f) {
              #pragma unroll
              for (int p = 0; p < 8; ++p) {
                g[p] = fminf(g[p], clamp_val);
                u[p] = fmaxf(fminf(u[p], clamp_val), -clamp_val);
              }
            }
            #pragma unroll
            for (int p = 0; p < 8; ++p) sg[p] = __ppu_sgmdf(g[p]);
            #pragma unroll
            for (int p = 0; p < 8; ++p) g[p] = g[p] * sg[p] * u[p];
            float am = fmaxf(fmaxf(fabsf(g[0]), fabsf(g[1])), fmaxf(fabsf(g[2]), fabsf(g[3])));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(g[4]), fabsf(g[5])), fmaxf(fabsf(g[6]), fabsf(g[7]))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            unsigned int am_bits = __float_as_uint(am);
            unsigned int sb = (((am_bits > 0x2EDBE6FFu ? am_bits : 0x2EDBE6FFu) - 0x1400000u) + 0x007FFFFFu) & 0x7F800000u;
            unsigned char e8m0 = static_cast<unsigned char>(sb >> 23);
            float sc_inv = __uint_as_float((254u << 23) - sb);
            unsigned char pairs[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float lo = g[p * 2] * sc_inv;
              const float hi = g[p * 2 + 1] * sc_inv;
              asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;" : "=c"(pairs[p]) : "f"(hi), "f"(lo));
            }
            const unsigned int x = static_cast<unsigned int>(pairs[0]) | (static_cast<unsigned int>(pairs[1]) << 8) | (static_cast<unsigned int>(pairs[2]) << 16) | (static_cast<unsigned int>(pairs[3]) << 24);
            const unsigned int other = __shfl_xor_sync(0xffffffffu, x, 1);
            const unsigned int evens = (x & 0x0f0f0f0fu) | ((other << 4) & 0xf0f0f0f0u);
            const unsigned int odds = ((x >> 4) & 0x0f0f0f0fu) | (other & 0xf0f0f0f0u);
            const unsigned int w_lo = __byte_perm(evens, odds, 0x5140u);
            const unsigned int w_hi = __byte_perm(evens, odds, 0x7362u);
            unsigned int o_lo = __shfl_xor_sync(0xffffffffu, w_lo, 2);
            unsigned int o_hi = __shfl_xor_sync(0xffffffffu, w_hi, 2);
            if (c4 == 0 && local_r < epi_m_active) {
              unsigned int u0 = __byte_perm(w_lo, o_lo, 0x5140u);
              unsigned int u1 = __byte_perm(w_lo, o_lo, 0x7362u);
              unsigned int u2 = __byte_perm(w_hi, o_hi, 0x5140u);
              unsigned int u3 = __byte_perm(w_hi, o_hi, 0x7362u);
              sEpi1_fp4[local_r * 5 + wn] = make_uint4(u0, u1, u2, u3);
              sEpi1_sf[local_r * 4 + wn] = e8m0;
            }
          }
          {
            const int local_r = wm * 64 + 0 + 8 + r4;
            float g[8], u[8], sg[8];
            g[0] = c_0_0[2]; u[0] = c_0_0[3]; g[1] = c_0_0[6]; u[1] = c_0_0[7];
            g[2] = c_0_1[2]; u[2] = c_0_1[3]; g[3] = c_0_1[6]; u[3] = c_0_1[7];
            g[4] = c_0_2[2]; u[4] = c_0_2[3]; g[5] = c_0_2[6]; u[5] = c_0_2[7];
            g[6] = c_0_3[2]; u[6] = c_0_3[3]; g[7] = c_0_3[6]; u[7] = c_0_3[7];
            if (clamp_val >= 0.0f) {
              #pragma unroll
              for (int p = 0; p < 8; ++p) {
                g[p] = fminf(g[p], clamp_val);
                u[p] = fmaxf(fminf(u[p], clamp_val), -clamp_val);
              }
            }
            #pragma unroll
            for (int p = 0; p < 8; ++p) sg[p] = __ppu_sgmdf(g[p]);
            #pragma unroll
            for (int p = 0; p < 8; ++p) g[p] = g[p] * sg[p] * u[p];
            float am = fmaxf(fmaxf(fabsf(g[0]), fabsf(g[1])), fmaxf(fabsf(g[2]), fabsf(g[3])));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(g[4]), fabsf(g[5])), fmaxf(fabsf(g[6]), fabsf(g[7]))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            unsigned int am_bits = __float_as_uint(am);
            unsigned int sb = (((am_bits > 0x2EDBE6FFu ? am_bits : 0x2EDBE6FFu) - 0x1400000u) + 0x007FFFFFu) & 0x7F800000u;
            unsigned char e8m0 = static_cast<unsigned char>(sb >> 23);
            float sc_inv = __uint_as_float((254u << 23) - sb);
            unsigned char pairs[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float lo = g[p * 2] * sc_inv;
              const float hi = g[p * 2 + 1] * sc_inv;
              asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;" : "=c"(pairs[p]) : "f"(hi), "f"(lo));
            }
            const unsigned int x = static_cast<unsigned int>(pairs[0]) | (static_cast<unsigned int>(pairs[1]) << 8) | (static_cast<unsigned int>(pairs[2]) << 16) | (static_cast<unsigned int>(pairs[3]) << 24);
            const unsigned int other = __shfl_xor_sync(0xffffffffu, x, 1);
            const unsigned int evens = (x & 0x0f0f0f0fu) | ((other << 4) & 0xf0f0f0f0u);
            const unsigned int odds = ((x >> 4) & 0x0f0f0f0fu) | (other & 0xf0f0f0f0u);
            const unsigned int w_lo = __byte_perm(evens, odds, 0x5140u);
            const unsigned int w_hi = __byte_perm(evens, odds, 0x7362u);
            unsigned int o_lo = __shfl_xor_sync(0xffffffffu, w_lo, 2);
            unsigned int o_hi = __shfl_xor_sync(0xffffffffu, w_hi, 2);
            if (c4 == 0 && local_r < epi_m_active) {
              unsigned int u0 = __byte_perm(w_lo, o_lo, 0x5140u);
              unsigned int u1 = __byte_perm(w_lo, o_lo, 0x7362u);
              unsigned int u2 = __byte_perm(w_hi, o_hi, 0x5140u);
              unsigned int u3 = __byte_perm(w_hi, o_hi, 0x7362u);
              sEpi1_fp4[local_r * 5 + wn] = make_uint4(u0, u1, u2, u3);
              sEpi1_sf[local_r * 4 + wn] = e8m0;
            }
          }
        }
        if (wm * 64 + 16 < epi_m_active) {
          {
            const int local_r = wm * 64 + 16 + 0 + r4;
            float g[8], u[8], sg[8];
            g[0] = c_1_0[0]; u[0] = c_1_0[1]; g[1] = c_1_0[4]; u[1] = c_1_0[5];
            g[2] = c_1_1[0]; u[2] = c_1_1[1]; g[3] = c_1_1[4]; u[3] = c_1_1[5];
            g[4] = c_1_2[0]; u[4] = c_1_2[1]; g[5] = c_1_2[4]; u[5] = c_1_2[5];
            g[6] = c_1_3[0]; u[6] = c_1_3[1]; g[7] = c_1_3[4]; u[7] = c_1_3[5];
            if (clamp_val >= 0.0f) {
              #pragma unroll
              for (int p = 0; p < 8; ++p) {
                g[p] = fminf(g[p], clamp_val);
                u[p] = fmaxf(fminf(u[p], clamp_val), -clamp_val);
              }
            }
            #pragma unroll
            for (int p = 0; p < 8; ++p) sg[p] = __ppu_sgmdf(g[p]);
            #pragma unroll
            for (int p = 0; p < 8; ++p) g[p] = g[p] * sg[p] * u[p];
            float am = fmaxf(fmaxf(fabsf(g[0]), fabsf(g[1])), fmaxf(fabsf(g[2]), fabsf(g[3])));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(g[4]), fabsf(g[5])), fmaxf(fabsf(g[6]), fabsf(g[7]))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            unsigned int am_bits = __float_as_uint(am);
            unsigned int sb = (((am_bits > 0x2EDBE6FFu ? am_bits : 0x2EDBE6FFu) - 0x1400000u) + 0x007FFFFFu) & 0x7F800000u;
            unsigned char e8m0 = static_cast<unsigned char>(sb >> 23);
            float sc_inv = __uint_as_float((254u << 23) - sb);
            unsigned char pairs[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float lo = g[p * 2] * sc_inv;
              const float hi = g[p * 2 + 1] * sc_inv;
              asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;" : "=c"(pairs[p]) : "f"(hi), "f"(lo));
            }
            const unsigned int x = static_cast<unsigned int>(pairs[0]) | (static_cast<unsigned int>(pairs[1]) << 8) | (static_cast<unsigned int>(pairs[2]) << 16) | (static_cast<unsigned int>(pairs[3]) << 24);
            const unsigned int other = __shfl_xor_sync(0xffffffffu, x, 1);
            const unsigned int evens = (x & 0x0f0f0f0fu) | ((other << 4) & 0xf0f0f0f0u);
            const unsigned int odds = ((x >> 4) & 0x0f0f0f0fu) | (other & 0xf0f0f0f0u);
            const unsigned int w_lo = __byte_perm(evens, odds, 0x5140u);
            const unsigned int w_hi = __byte_perm(evens, odds, 0x7362u);
            unsigned int o_lo = __shfl_xor_sync(0xffffffffu, w_lo, 2);
            unsigned int o_hi = __shfl_xor_sync(0xffffffffu, w_hi, 2);
            if (c4 == 0 && local_r < epi_m_active) {
              unsigned int u0 = __byte_perm(w_lo, o_lo, 0x5140u);
              unsigned int u1 = __byte_perm(w_lo, o_lo, 0x7362u);
              unsigned int u2 = __byte_perm(w_hi, o_hi, 0x5140u);
              unsigned int u3 = __byte_perm(w_hi, o_hi, 0x7362u);
              sEpi1_fp4[local_r * 5 + wn] = make_uint4(u0, u1, u2, u3);
              sEpi1_sf[local_r * 4 + wn] = e8m0;
            }
          }
          {
            const int local_r = wm * 64 + 16 + 8 + r4;
            float g[8], u[8], sg[8];
            g[0] = c_1_0[2]; u[0] = c_1_0[3]; g[1] = c_1_0[6]; u[1] = c_1_0[7];
            g[2] = c_1_1[2]; u[2] = c_1_1[3]; g[3] = c_1_1[6]; u[3] = c_1_1[7];
            g[4] = c_1_2[2]; u[4] = c_1_2[3]; g[5] = c_1_2[6]; u[5] = c_1_2[7];
            g[6] = c_1_3[2]; u[6] = c_1_3[3]; g[7] = c_1_3[6]; u[7] = c_1_3[7];
            if (clamp_val >= 0.0f) {
              #pragma unroll
              for (int p = 0; p < 8; ++p) {
                g[p] = fminf(g[p], clamp_val);
                u[p] = fmaxf(fminf(u[p], clamp_val), -clamp_val);
              }
            }
            #pragma unroll
            for (int p = 0; p < 8; ++p) sg[p] = __ppu_sgmdf(g[p]);
            #pragma unroll
            for (int p = 0; p < 8; ++p) g[p] = g[p] * sg[p] * u[p];
            float am = fmaxf(fmaxf(fabsf(g[0]), fabsf(g[1])), fmaxf(fabsf(g[2]), fabsf(g[3])));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(g[4]), fabsf(g[5])), fmaxf(fabsf(g[6]), fabsf(g[7]))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            unsigned int am_bits = __float_as_uint(am);
            unsigned int sb = (((am_bits > 0x2EDBE6FFu ? am_bits : 0x2EDBE6FFu) - 0x1400000u) + 0x007FFFFFu) & 0x7F800000u;
            unsigned char e8m0 = static_cast<unsigned char>(sb >> 23);
            float sc_inv = __uint_as_float((254u << 23) - sb);
            unsigned char pairs[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float lo = g[p * 2] * sc_inv;
              const float hi = g[p * 2 + 1] * sc_inv;
              asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;" : "=c"(pairs[p]) : "f"(hi), "f"(lo));
            }
            const unsigned int x = static_cast<unsigned int>(pairs[0]) | (static_cast<unsigned int>(pairs[1]) << 8) | (static_cast<unsigned int>(pairs[2]) << 16) | (static_cast<unsigned int>(pairs[3]) << 24);
            const unsigned int other = __shfl_xor_sync(0xffffffffu, x, 1);
            const unsigned int evens = (x & 0x0f0f0f0fu) | ((other << 4) & 0xf0f0f0f0u);
            const unsigned int odds = ((x >> 4) & 0x0f0f0f0fu) | (other & 0xf0f0f0f0u);
            const unsigned int w_lo = __byte_perm(evens, odds, 0x5140u);
            const unsigned int w_hi = __byte_perm(evens, odds, 0x7362u);
            unsigned int o_lo = __shfl_xor_sync(0xffffffffu, w_lo, 2);
            unsigned int o_hi = __shfl_xor_sync(0xffffffffu, w_hi, 2);
            if (c4 == 0 && local_r < epi_m_active) {
              unsigned int u0 = __byte_perm(w_lo, o_lo, 0x5140u);
              unsigned int u1 = __byte_perm(w_lo, o_lo, 0x7362u);
              unsigned int u2 = __byte_perm(w_hi, o_hi, 0x5140u);
              unsigned int u3 = __byte_perm(w_hi, o_hi, 0x7362u);
              sEpi1_fp4[local_r * 5 + wn] = make_uint4(u0, u1, u2, u3);
              sEpi1_sf[local_r * 4 + wn] = e8m0;
            }
          }
        }
        if (wm * 64 + 32 < epi_m_active) {
          {
            const int local_r = wm * 64 + 32 + 0 + r4;
            float g[8], u[8], sg[8];
            g[0] = c_2_0[0]; u[0] = c_2_0[1]; g[1] = c_2_0[4]; u[1] = c_2_0[5];
            g[2] = c_2_1[0]; u[2] = c_2_1[1]; g[3] = c_2_1[4]; u[3] = c_2_1[5];
            g[4] = c_2_2[0]; u[4] = c_2_2[1]; g[5] = c_2_2[4]; u[5] = c_2_2[5];
            g[6] = c_2_3[0]; u[6] = c_2_3[1]; g[7] = c_2_3[4]; u[7] = c_2_3[5];
            if (clamp_val >= 0.0f) {
              #pragma unroll
              for (int p = 0; p < 8; ++p) {
                g[p] = fminf(g[p], clamp_val);
                u[p] = fmaxf(fminf(u[p], clamp_val), -clamp_val);
              }
            }
            #pragma unroll
            for (int p = 0; p < 8; ++p) sg[p] = __ppu_sgmdf(g[p]);
            #pragma unroll
            for (int p = 0; p < 8; ++p) g[p] = g[p] * sg[p] * u[p];
            float am = fmaxf(fmaxf(fabsf(g[0]), fabsf(g[1])), fmaxf(fabsf(g[2]), fabsf(g[3])));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(g[4]), fabsf(g[5])), fmaxf(fabsf(g[6]), fabsf(g[7]))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            unsigned int am_bits = __float_as_uint(am);
            unsigned int sb = (((am_bits > 0x2EDBE6FFu ? am_bits : 0x2EDBE6FFu) - 0x1400000u) + 0x007FFFFFu) & 0x7F800000u;
            unsigned char e8m0 = static_cast<unsigned char>(sb >> 23);
            float sc_inv = __uint_as_float((254u << 23) - sb);
            unsigned char pairs[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float lo = g[p * 2] * sc_inv;
              const float hi = g[p * 2 + 1] * sc_inv;
              asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;" : "=c"(pairs[p]) : "f"(hi), "f"(lo));
            }
            const unsigned int x = static_cast<unsigned int>(pairs[0]) | (static_cast<unsigned int>(pairs[1]) << 8) | (static_cast<unsigned int>(pairs[2]) << 16) | (static_cast<unsigned int>(pairs[3]) << 24);
            const unsigned int other = __shfl_xor_sync(0xffffffffu, x, 1);
            const unsigned int evens = (x & 0x0f0f0f0fu) | ((other << 4) & 0xf0f0f0f0u);
            const unsigned int odds = ((x >> 4) & 0x0f0f0f0fu) | (other & 0xf0f0f0f0u);
            const unsigned int w_lo = __byte_perm(evens, odds, 0x5140u);
            const unsigned int w_hi = __byte_perm(evens, odds, 0x7362u);
            unsigned int o_lo = __shfl_xor_sync(0xffffffffu, w_lo, 2);
            unsigned int o_hi = __shfl_xor_sync(0xffffffffu, w_hi, 2);
            if (c4 == 0 && local_r < epi_m_active) {
              unsigned int u0 = __byte_perm(w_lo, o_lo, 0x5140u);
              unsigned int u1 = __byte_perm(w_lo, o_lo, 0x7362u);
              unsigned int u2 = __byte_perm(w_hi, o_hi, 0x5140u);
              unsigned int u3 = __byte_perm(w_hi, o_hi, 0x7362u);
              sEpi1_fp4[local_r * 5 + wn] = make_uint4(u0, u1, u2, u3);
              sEpi1_sf[local_r * 4 + wn] = e8m0;
            }
          }
          {
            const int local_r = wm * 64 + 32 + 8 + r4;
            float g[8], u[8], sg[8];
            g[0] = c_2_0[2]; u[0] = c_2_0[3]; g[1] = c_2_0[6]; u[1] = c_2_0[7];
            g[2] = c_2_1[2]; u[2] = c_2_1[3]; g[3] = c_2_1[6]; u[3] = c_2_1[7];
            g[4] = c_2_2[2]; u[4] = c_2_2[3]; g[5] = c_2_2[6]; u[5] = c_2_2[7];
            g[6] = c_2_3[2]; u[6] = c_2_3[3]; g[7] = c_2_3[6]; u[7] = c_2_3[7];
            if (clamp_val >= 0.0f) {
              #pragma unroll
              for (int p = 0; p < 8; ++p) {
                g[p] = fminf(g[p], clamp_val);
                u[p] = fmaxf(fminf(u[p], clamp_val), -clamp_val);
              }
            }
            #pragma unroll
            for (int p = 0; p < 8; ++p) sg[p] = __ppu_sgmdf(g[p]);
            #pragma unroll
            for (int p = 0; p < 8; ++p) g[p] = g[p] * sg[p] * u[p];
            float am = fmaxf(fmaxf(fabsf(g[0]), fabsf(g[1])), fmaxf(fabsf(g[2]), fabsf(g[3])));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(g[4]), fabsf(g[5])), fmaxf(fabsf(g[6]), fabsf(g[7]))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            unsigned int am_bits = __float_as_uint(am);
            unsigned int sb = (((am_bits > 0x2EDBE6FFu ? am_bits : 0x2EDBE6FFu) - 0x1400000u) + 0x007FFFFFu) & 0x7F800000u;
            unsigned char e8m0 = static_cast<unsigned char>(sb >> 23);
            float sc_inv = __uint_as_float((254u << 23) - sb);
            unsigned char pairs[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float lo = g[p * 2] * sc_inv;
              const float hi = g[p * 2 + 1] * sc_inv;
              asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;" : "=c"(pairs[p]) : "f"(hi), "f"(lo));
            }
            const unsigned int x = static_cast<unsigned int>(pairs[0]) | (static_cast<unsigned int>(pairs[1]) << 8) | (static_cast<unsigned int>(pairs[2]) << 16) | (static_cast<unsigned int>(pairs[3]) << 24);
            const unsigned int other = __shfl_xor_sync(0xffffffffu, x, 1);
            const unsigned int evens = (x & 0x0f0f0f0fu) | ((other << 4) & 0xf0f0f0f0u);
            const unsigned int odds = ((x >> 4) & 0x0f0f0f0fu) | (other & 0xf0f0f0f0u);
            const unsigned int w_lo = __byte_perm(evens, odds, 0x5140u);
            const unsigned int w_hi = __byte_perm(evens, odds, 0x7362u);
            unsigned int o_lo = __shfl_xor_sync(0xffffffffu, w_lo, 2);
            unsigned int o_hi = __shfl_xor_sync(0xffffffffu, w_hi, 2);
            if (c4 == 0 && local_r < epi_m_active) {
              unsigned int u0 = __byte_perm(w_lo, o_lo, 0x5140u);
              unsigned int u1 = __byte_perm(w_lo, o_lo, 0x7362u);
              unsigned int u2 = __byte_perm(w_hi, o_hi, 0x5140u);
              unsigned int u3 = __byte_perm(w_hi, o_hi, 0x7362u);
              sEpi1_fp4[local_r * 5 + wn] = make_uint4(u0, u1, u2, u3);
              sEpi1_sf[local_r * 4 + wn] = e8m0;
            }
          }
        }
        if (wm * 64 + 48 < epi_m_active) {
          {
            const int local_r = wm * 64 + 48 + 0 + r4;
            float g[8], u[8], sg[8];
            g[0] = c_3_0[0]; u[0] = c_3_0[1]; g[1] = c_3_0[4]; u[1] = c_3_0[5];
            g[2] = c_3_1[0]; u[2] = c_3_1[1]; g[3] = c_3_1[4]; u[3] = c_3_1[5];
            g[4] = c_3_2[0]; u[4] = c_3_2[1]; g[5] = c_3_2[4]; u[5] = c_3_2[5];
            g[6] = c_3_3[0]; u[6] = c_3_3[1]; g[7] = c_3_3[4]; u[7] = c_3_3[5];
            if (clamp_val >= 0.0f) {
              #pragma unroll
              for (int p = 0; p < 8; ++p) {
                g[p] = fminf(g[p], clamp_val);
                u[p] = fmaxf(fminf(u[p], clamp_val), -clamp_val);
              }
            }
            #pragma unroll
            for (int p = 0; p < 8; ++p) sg[p] = __ppu_sgmdf(g[p]);
            #pragma unroll
            for (int p = 0; p < 8; ++p) g[p] = g[p] * sg[p] * u[p];
            float am = fmaxf(fmaxf(fabsf(g[0]), fabsf(g[1])), fmaxf(fabsf(g[2]), fabsf(g[3])));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(g[4]), fabsf(g[5])), fmaxf(fabsf(g[6]), fabsf(g[7]))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            unsigned int am_bits = __float_as_uint(am);
            unsigned int sb = (((am_bits > 0x2EDBE6FFu ? am_bits : 0x2EDBE6FFu) - 0x1400000u) + 0x007FFFFFu) & 0x7F800000u;
            unsigned char e8m0 = static_cast<unsigned char>(sb >> 23);
            float sc_inv = __uint_as_float((254u << 23) - sb);
            unsigned char pairs[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float lo = g[p * 2] * sc_inv;
              const float hi = g[p * 2 + 1] * sc_inv;
              asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;" : "=c"(pairs[p]) : "f"(hi), "f"(lo));
            }
            const unsigned int x = static_cast<unsigned int>(pairs[0]) | (static_cast<unsigned int>(pairs[1]) << 8) | (static_cast<unsigned int>(pairs[2]) << 16) | (static_cast<unsigned int>(pairs[3]) << 24);
            const unsigned int other = __shfl_xor_sync(0xffffffffu, x, 1);
            const unsigned int evens = (x & 0x0f0f0f0fu) | ((other << 4) & 0xf0f0f0f0u);
            const unsigned int odds = ((x >> 4) & 0x0f0f0f0fu) | (other & 0xf0f0f0f0u);
            const unsigned int w_lo = __byte_perm(evens, odds, 0x5140u);
            const unsigned int w_hi = __byte_perm(evens, odds, 0x7362u);
            unsigned int o_lo = __shfl_xor_sync(0xffffffffu, w_lo, 2);
            unsigned int o_hi = __shfl_xor_sync(0xffffffffu, w_hi, 2);
            if (c4 == 0 && local_r < epi_m_active) {
              unsigned int u0 = __byte_perm(w_lo, o_lo, 0x5140u);
              unsigned int u1 = __byte_perm(w_lo, o_lo, 0x7362u);
              unsigned int u2 = __byte_perm(w_hi, o_hi, 0x5140u);
              unsigned int u3 = __byte_perm(w_hi, o_hi, 0x7362u);
              sEpi1_fp4[local_r * 5 + wn] = make_uint4(u0, u1, u2, u3);
              sEpi1_sf[local_r * 4 + wn] = e8m0;
            }
          }
          {
            const int local_r = wm * 64 + 48 + 8 + r4;
            float g[8], u[8], sg[8];
            g[0] = c_3_0[2]; u[0] = c_3_0[3]; g[1] = c_3_0[6]; u[1] = c_3_0[7];
            g[2] = c_3_1[2]; u[2] = c_3_1[3]; g[3] = c_3_1[6]; u[3] = c_3_1[7];
            g[4] = c_3_2[2]; u[4] = c_3_2[3]; g[5] = c_3_2[6]; u[5] = c_3_2[7];
            g[6] = c_3_3[2]; u[6] = c_3_3[3]; g[7] = c_3_3[6]; u[7] = c_3_3[7];
            if (clamp_val >= 0.0f) {
              #pragma unroll
              for (int p = 0; p < 8; ++p) {
                g[p] = fminf(g[p], clamp_val);
                u[p] = fmaxf(fminf(u[p], clamp_val), -clamp_val);
              }
            }
            #pragma unroll
            for (int p = 0; p < 8; ++p) sg[p] = __ppu_sgmdf(g[p]);
            #pragma unroll
            for (int p = 0; p < 8; ++p) g[p] = g[p] * sg[p] * u[p];
            float am = fmaxf(fmaxf(fabsf(g[0]), fabsf(g[1])), fmaxf(fabsf(g[2]), fabsf(g[3])));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(g[4]), fabsf(g[5])), fmaxf(fabsf(g[6]), fabsf(g[7]))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            unsigned int am_bits = __float_as_uint(am);
            unsigned int sb = (((am_bits > 0x2EDBE6FFu ? am_bits : 0x2EDBE6FFu) - 0x1400000u) + 0x007FFFFFu) & 0x7F800000u;
            unsigned char e8m0 = static_cast<unsigned char>(sb >> 23);
            float sc_inv = __uint_as_float((254u << 23) - sb);
            unsigned char pairs[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float lo = g[p * 2] * sc_inv;
              const float hi = g[p * 2 + 1] * sc_inv;
              asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;" : "=c"(pairs[p]) : "f"(hi), "f"(lo));
            }
            const unsigned int x = static_cast<unsigned int>(pairs[0]) | (static_cast<unsigned int>(pairs[1]) << 8) | (static_cast<unsigned int>(pairs[2]) << 16) | (static_cast<unsigned int>(pairs[3]) << 24);
            const unsigned int other = __shfl_xor_sync(0xffffffffu, x, 1);
            const unsigned int evens = (x & 0x0f0f0f0fu) | ((other << 4) & 0xf0f0f0f0u);
            const unsigned int odds = ((x >> 4) & 0x0f0f0f0fu) | (other & 0xf0f0f0f0u);
            const unsigned int w_lo = __byte_perm(evens, odds, 0x5140u);
            const unsigned int w_hi = __byte_perm(evens, odds, 0x7362u);
            unsigned int o_lo = __shfl_xor_sync(0xffffffffu, w_lo, 2);
            unsigned int o_hi = __shfl_xor_sync(0xffffffffu, w_hi, 2);
            if (c4 == 0 && local_r < epi_m_active) {
              unsigned int u0 = __byte_perm(w_lo, o_lo, 0x5140u);
              unsigned int u1 = __byte_perm(w_lo, o_lo, 0x7362u);
              unsigned int u2 = __byte_perm(w_hi, o_hi, 0x5140u);
              unsigned int u3 = __byte_perm(w_hi, o_hi, 0x7362u);
              sEpi1_fp4[local_r * 5 + wn] = make_uint4(u0, u1, u2, u3);
              sEpi1_sf[local_r * 4 + wn] = e8m0;
            }
          }
        }
        if (k_tiles == 0) {
        if (phase == 0 && tid == 0) {
          if (nxt_tid < total_tasks) {
            unsigned int t_aft = ((nxt_tid & 1u) == 0u) ? (nxt_tid + 1u) : atomicAdd(ctrl + 0, 2u);
            sTicket[0] = t_aft;
            if (t_aft < total_tasks) {
              const uint4 qt = __ldcg(tasks + t_aft);
              reinterpret_cast<uint4*>(sTicket + 4)[0] = qt;
              int ngmb = static_cast<int>(qt.w);
              unsigned int nobs = __ldbl(copy_ready + ngmb);
              sTicket[1] = ((nobs - want1_flag) <= 6u) ? (((nobs - want2_flag) <= 5u) ? 2u : 1u) : 0u;
            } else {
              sTicket[1] = 0u;
            }
          } else {
            sTicket[0] = total_tasks;
            sTicket[1] = 0u;
          }
        }
        }
        __ppu_barrier_sync(0, 512, 1);
      { unsigned int id = sTicket[0]; if (id < total_tasks) queued_task = reinterpret_cast<const uint4*>(sTicket + 4)[0]; }
        {
          const int total_u4 = epi_m_active * 4;
          const int row_u4_stride = inter >> 5;
          uint4* l2a_base = reinterpret_cast<uint4*>(l2acts_ptr) + static_cast<long long>(epi_global_mb) * 256 * row_u4_stride + epi_n_block * 4;
          for (int idx = tid; idx < total_u4; idx += 512) {
            const int r = idx >> 2;
            const int c = idx & 3;
            const uint4 fv = sEpi1_fp4[r * 5 + c];
            l2a_base[static_cast<long long>(r) * row_u4_stride + c] = fv;
          }
          if (tid < 64) {
            const int s = tid / 32;
            const int r0 = (tid - s * 32) * 8;
            const unsigned short* s_sf16 = reinterpret_cast<const unsigned short*>(sEpi1_sf);
            auto pack2 = [&](int r) -> unsigned int {
              unsigned int lo = (r < epi_m_active) ? static_cast<unsigned int>(s_sf16[r * 2 + s]) : 0u;
              unsigned int hi = (r + 1 < epi_m_active) ? static_cast<unsigned int>(s_sf16[(r + 1) * 2 + s]) : 0u;
              return lo | (hi << 16);
            };
            const uint4 sfv = make_uint4(pack2(r0), pack2(r0 + 2), pack2(r0 + 4), pack2(r0 + 6));
            uint4* dst_sf = reinterpret_cast<uint4*>(
                reinterpret_cast<unsigned short*>(l2sf_ptr) +
                (static_cast<long long>(epi_global_mb) * (inter >> 6) + epi_n_block * 2 + s) * 256 + r0);
            *dst_sf = sfv;
          }
        }
        cur_stripe2_done = (nxt_stat == 2u);
        cur_tid = nxt_tid;
        nxt_tid = sTicket[0];
        nxt_stat = sTicket[1];
      }
      pipe_hot = overlap_next;
    }

      {
        void* arrived_ptr = ctrl + 4;

  __syncwarp();
  if ((threadIdx.x & 31u) == 0u) {
    asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    constexpr unsigned int kFinishTag = 0x80000000u;
    unsigned int* counter = reinterpret_cast<unsigned int*>(arrived_ptr);
    unsigned int add_val = (blockIdx.x == 0) ? (kFinishTag - static_cast<unsigned int>(num_ctas - 1)) : 1u;
    unsigned int old_val;
    asm volatile("ppu.atom.add.release.gpu.global.u32 %0, [%1], %2;"
                 : "=r"(old_val) : "l"(counter), "r"(add_val) : "memory");
    unsigned int new_val;
    do {
      asm volatile("ppu.ld.acquire.gpu.global.b32 %0, [%1];"
                   : "=r"(new_val) : "l"(counter) : "memory");
    } while (((new_val ^ old_val) & kFinishTag) == 0u);
  }
  __syncthreads();

      }
      if (cta_id == 0 && tid == 0) {
        __stbl(ctrl + 7, gen);
        reinterpret_cast<unsigned long long*>(own_base + 64)[4] = clock64();
        const unsigned int prev_dg_word = __ldbl(dg_arrival_ptr);
        const unsigned int prev_dg_gen = prev_dg_word >> 1;
        const unsigned int next_dg_gen = prev_dg_gen >= ((1u << 27) - 1u) ? 2u : prev_dg_gen + 1u;
        __stbl(dg_arrival_ptr, (next_dg_gen << 1) | 1u);
        __threadfence();
      }
  }


  }
}
#endif

#ifdef MEGA_MOE_STAGED_DEFINE_L2
extern "C" __global__ __launch_bounds__(512, 1) void mega_moe_staged_l2_kernel(
    const unsigned long long* peer_bases_ptr,
    const unsigned long long* ctrl_peer_bases_ptr,
    const unsigned int* tasks_l2_ptr,
    const unsigned int* src_info_ptr,
    const unsigned char* l2acts_ptr,
    const unsigned short* l2sf_ptr,
    const unsigned char* w2_ptr,
    const unsigned short* w2sf_ptr,
    int raw_stride, int my_rank, long long off_scatter) {
  extern __shared__ char smem_storage[];
  void* smem_ptr = smem_storage;
  constexpr int hidden = MEGA_MOE_STAGED_HIDDEN;
  constexpr int inter = MEGA_MOE_STAGED_INTER;
  constexpr int num_experts = MEGA_MOE_STAGED_NUM_EXPERTS;
  constexpr int topk = MEGA_MOE_STAGED_TOPK;
  constexpr int ep_size = MEGA_MOE_STAGED_EP_SIZE;
  constexpr int allow_helpers = MEGA_MOE_STAGED_ALLOW_HELPERS;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = __ppu_read_firstlane(tid >> 5);
  const int lane = tid & 31;
  const int bdim = 512;
  const int wm = warp % 4;
  const int wn = warp / 4;
  const int r4 = lane >> 2;
  const int c4 = lane & 3;
  const int cta_id = static_cast<int>(blockIdx.x);
  const int num_ctas = static_cast<int>(gridDim.x);

  const unsigned long long* peer_bases = reinterpret_cast<const unsigned long long*>(peer_bases_ptr);
  const unsigned long long* ctrl_peers = reinterpret_cast<const unsigned long long*>(ctrl_peer_bases_ptr);
  const unsigned long long own_base = peer_bases[my_rank];
  const unsigned long long ctrl_own = ctrl_peers[my_rank];
  unsigned int* ctrl = reinterpret_cast<unsigned int*>(ctrl_own + 0);
  const unsigned int gen = __ldbl(ctrl + 7);
  const unsigned int parity = gen & 1u;
  const int scatter_mask = static_cast<int>(__ldbl(reinterpret_cast<const unsigned int*>(ctrl_own + 10088)));

  unsigned int* sTicket = reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned char*>(smem_ptr) + 242432);
  unsigned long long* sPeerBase = reinterpret_cast<unsigned long long*>(sTicket + 8);
  if (tid < ep_size && tid < 44) sPeerBase[tid] = peer_bases[tid];
  if (tid == 0) { sTicket[0] = 0u; sTicket[3] = 0u; }
  __syncthreads();
  auto get_peer_base = [&](int r) -> unsigned long long {
    return (r < 44) ? sPeerBase[r] : __ldg(peer_bases + r);
  };

  unsigned char* sA = reinterpret_cast<unsigned char*>(smem_ptr);
  unsigned char* sB = sA + 98304;
  unsigned short* sSFA = reinterpret_cast<unsigned short*>(sB + 98304);
  unsigned short* sSFB = reinterpret_cast<unsigned short*>(reinterpret_cast<unsigned char*>(sSFA) + 6528);
  const unsigned int sA_sm = static_cast<unsigned int>(__cvta_generic_to_shared(sA));
  const unsigned int sB_sm = static_cast<unsigned int>(__cvta_generic_to_shared(sB));
  const unsigned int sSFA_sm = static_cast<unsigned int>(__cvta_generic_to_shared(sSFA));
  const unsigned int sSFB_sm = static_cast<unsigned int>(__cvta_generic_to_shared(sSFB));
  const unsigned int sb_base_16b = (sB_sm >> 4) + static_cast<unsigned int>(wn * 512);
  const int lane_sfa_off = (lane < 8) ? (((lane >> 1) * 16) + ((lane & 1) * 8)) : 0;
  const int sfb_base_off = wn * 272 + ((lane < 8) ? (((lane >> 1) * 16) + ((lane & 1) * 8)) : 0);
  const unsigned int ssfb_base_b = sSFB_sm + static_cast<unsigned int>(sfb_base_off * 2);

  const unsigned int total_tasks = __ldcg(ctrl + 3);
  const uint4* tasks = reinterpret_cast<const uint4*>(tasks_l2_ptr);
  const unsigned char* A_all = reinterpret_cast<const unsigned char*>(l2acts_ptr);
  const unsigned short* ASF_all = reinterpret_cast<const unsigned short*>(l2sf_ptr);
  const unsigned char* W_all = reinterpret_cast<const unsigned char*>(w2_ptr);
  const unsigned short* WSF_all = reinterpret_cast<const unsigned short*>(w2sf_ptr);
  const int K_dim = inter;
  const int N_dim = hidden;
  const int K_half = K_dim >> 1;
  const int K_b16 = K_dim >> 2;
  const int K_sf16 = K_dim >> 6;
  const int k_tiles = K_half >> 7;
  const long long w_exp_stride = static_cast<long long>(N_dim) * K_half;
  const long long wsf_exp_stride = static_cast<long long>(K_sf16) * N_dim;
  const int original_local = num_experts / ep_size;
  const bool borrowed = allow_helpers &&
      (ep_size == 4 || ep_size == 8 || ep_size == 16 || ep_size == 32 || ep_size == 64) &&
      num_experts + 8 * ep_size <= 1024 && original_local + 8 <= 256 &&
      static_cast<long long>(raw_stride) * ep_size * topk >= 768;
  const unsigned long long w1bytes = (long long)hidden * inter, s1bytes = w1bytes / 16;
  const unsigned long long w2bytes = w1bytes / 2;
  const unsigned long long aux = own_base + ((off_scatter + 2ll * raw_stride * hidden * topk * 2ll + 511ll) & ~511ll) + 2048;
  auto weight_bank = [&](int e) {
    if (!borrowed || e < original_local) return W_all + (long long)e * w_exp_stride;
    {
      int g = __ldbl((const int*)(own_base + ((off_scatter + 2ll * raw_stride * hidden * topk * 2ll + 511ll) & ~511ll)) + e - original_local);
      const auto* arrived = reinterpret_cast<const unsigned int*>(own_base + 11392) + g / original_local;
      unsigned int ready;
      do { asm volatile("ppu.ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(ready) : "l"(arrived) : "memory"); } while (ready != gen);
    }
    auto addr = aux + 8 * (w1bytes + s1bytes);
    return reinterpret_cast<const unsigned char*>(addr) + (long long)(e - original_local) * w_exp_stride;
  };
  auto scale_bank = [&](int e) {
    if (!borrowed || e < original_local) return WSF_all + (long long)e * wsf_exp_stride;
    auto addr = aux + 8 * (w1bytes + s1bytes + w2bytes);
    return reinterpret_cast<const unsigned short*>(addr) + (long long)(e - original_local) * wsf_exp_stride;
  };
  const unsigned long long row_sa = static_cast<unsigned long long>(K_half);
  const unsigned long long row_sb = static_cast<unsigned long long>(K_half);
  const unsigned long long pln_sb = row_sb * static_cast<unsigned long long>(N_dim);
  const unsigned long long row_sfa = static_cast<unsigned long long>(256) * 2ull;
  const unsigned long long pln_sfa = row_sfa * static_cast<unsigned long long>(K_sf16);
  const unsigned long long row_sfb = static_cast<unsigned long long>(N_dim) * 2ull;
  const unsigned long long pln_sfb = row_sfb * static_cast<unsigned long long>(K_sf16);

  auto issue_stage = [&](int kt_i, int stg_i,
                         const unsigned char* w_ptr_i, const unsigned short* wsf_ptr_i,
                         const unsigned char* a_ptr_i, const unsigned short* asf_ptr_i,
                         int ma_i, int n0_i, unsigned long long pln_sa_i,
                         bool wait1_i, bool wait2_i, int gmb_i) {
    (void)wait1_i; (void)wait2_i; (void)gmb_i;

        if (warp < 8 && lane == 0) {
          if (warp < 2) {
            const int b_half = warp;
            unsigned int sm = sB_sm + static_cast<unsigned int>(stg_i * 32768 + b_half * 16384);
            asm volatile(
                "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
                "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
                :: "r"(sm), "l"(w_ptr_i), "r"(K_b16), "r"(N_dim), "r"(1),
                   "r"(64), "r"(128), "r"(1),
                   "l"(row_sb), "l"(pln_sb),
                   "r"(kt_i * 64), "r"(n0_i + b_half * 128), "r"(0), "r"(0) : "memory");
          } else if (warp < 4) {
            const int a_half = warp - 2;
            if (a_half == 0 || ma_i > 128) {
              unsigned int sm = sA_sm + static_cast<unsigned int>(stg_i * 32768 + a_half * 16384);
              asm volatile(
                  "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
                  "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
                  :: "r"(sm), "l"(a_ptr_i), "r"(K_b16), "r"(ma_i), "r"(1),
                     "r"(64), "r"(128), "r"(1),
                     "l"(row_sa), "l"(pln_sa_i),
                     "r"(kt_i * 64), "r"(a_half * 128), "r"(0), "r"(0) : "memory");
            }
          } else if (warp < 6) {
            const int cm0 = (warp - 4) * 2;
            #pragma unroll
            for (int dc = 0; dc < 2; ++dc) {
              const int cm = cm0 + dc;
              if (cm < 4 && cm * 64 < ma_i) {
                unsigned int sm = sSFA_sm + static_cast<unsigned int>((stg_i * 1088 + cm * 272) * 2);
                asm volatile(
                    "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
                    "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
                    :: "r"(sm), "l"(asf_ptr_i), "r"(ma_i), "r"(K_sf16), "r"(1),
                       "r"(64), "r"(4), "r"(1),
                       "l"(row_sfa), "l"(pln_sfa),
                       "r"(cm * 64), "r"(kt_i * 4), "r"(0), "r"(0) : "memory");
              }
            }
          } else {
            const int cn0 = (warp - 6) * 2;
            #pragma unroll
            for (int dc = 0; dc < 2; ++dc) {
              const int cn = cn0 + dc;
              if (cn < 4) {
                unsigned int sm = sSFB_sm + static_cast<unsigned int>((stg_i * 1088 + cn * 272) * 2);
                asm volatile(
                    "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
                    "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
                    :: "r"(sm), "l"(wsf_ptr_i), "r"(N_dim), "r"(K_sf16), "r"(1),
                       "r"(64), "r"(4), "r"(1),
                       "l"(row_sfb), "l"(pln_sfb),
                       "r"(n0_i + cn * 64), "r"(kt_i * 4), "r"(0), "r"(0) : "memory");
              }
            }
          }
        }

  };

  int stg = 0;
  unsigned int sa_cur = 0u;
  unsigned int sb_cur = sb_base_16b;
  unsigned int ssfa_cur = 0u;
  unsigned int ssfb_cur = ssfb_base_b;
  bool pipe_hot = false;
  const bool need_wait1 = false;
  const bool need_wait2 = false;
  const unsigned int grid = static_cast<unsigned int>(num_ctas);
  const unsigned int waves = total_tasks / grid;
  const unsigned int tail = (waves > 5u ? waves - 3u : 2u) * grid;
  const bool do_tail_steal =
      (ep_size == 4 || ep_size == 8 || ep_size == 64) && tail < total_tasks;
  unsigned int cur_tid = static_cast<unsigned int>(cta_id);
  unsigned int nxt_tid = cur_tid + static_cast<unsigned int>(num_ctas);

  uint4 current_task;
  if (cur_tid < total_tasks) current_task = tasks[cur_tid];
  uint4 queued_task = make_uint4(0, 0, 0, 0);
  if (nxt_tid < total_tasks) queued_task = tasks[nxt_tid];
  #pragma clang loop licm(disable)
  while (cur_tid < total_tasks) {
    const uint4 task = current_task;
    const int e = static_cast<int>(task.x);
    const int m_active = static_cast<int>(task.y & 0xffffu);
    const int global_mb = static_cast<int>(task.w);
    const int n_block = static_cast<int>(task.z);
    const int n0 = n_block * 256;
    const bool is_quarter_m = (m_active <= 64);
    const bool is_half_m = (!is_quarter_m && m_active <= 128);
    const int wm_eff = is_quarter_m ? 16 : (is_half_m ? 32 : (m_active <= 192 ? 48 : 64));
    const int row0_eff = wm * wm_eff;
    const unsigned int sa_base_cur = (sA_sm >> 4) + static_cast<unsigned int>(row0_eff * 8);
    const unsigned int ssfa_base_cur =
        sSFA_sm + static_cast<unsigned int>((((row0_eff + lane_sfa_off) >> 6) * 272 + ((row0_eff + lane_sfa_off) & 63)) * 2);

    const unsigned char* w_e = weight_bank(e);
    const unsigned short* wsf_e = scale_bank(e);
    const unsigned char* a_base = A_all + static_cast<long long>(global_mb) * 256 * K_half;
    const unsigned short* asf_base = ASF_all + static_cast<long long>(global_mb) * K_sf16 * 256;
    const unsigned long long pln_sa = row_sa * static_cast<unsigned long long>(m_active);

    const bool overlap_next = (nxt_tid < total_tasks);
    const unsigned char* nxt_w_e = w_e;
    const unsigned short* nxt_wsf_e = wsf_e;
    const unsigned char* nxt_a_base = a_base;
    const unsigned short* nxt_asf_base = asf_base;
    int nxt_m_active = m_active;
    int nxt_n0 = n0;
    unsigned long long nxt_pln_sa = pln_sa;
    current_task = queued_task;
    if (overlap_next) {
      const uint4 nt = current_task;
      const int ne = static_cast<int>(nt.x);
      nxt_m_active = static_cast<int>(nt.y & 0xffffu);
      nxt_n0 = static_cast<int>(nt.z) * 256;
      const int ngmb = static_cast<int>(nt.w);
      nxt_w_e = weight_bank(ne);
      nxt_wsf_e = scale_bank(ne);
      nxt_a_base = A_all + static_cast<long long>(ngmb) * 256 * K_half;
      nxt_asf_base = ASF_all + static_cast<long long>(ngmb) * K_sf16 * 256;
      nxt_pln_sa = row_sa * static_cast<unsigned long long>(nxt_m_active);
    }
    if (!(do_tail_steal && nxt_tid + grid >= tail)) {
      unsigned int id = nxt_tid + grid;
      if (id < total_tasks) queued_task = tasks[id];
    }


      unsigned int scatter_item = 0xffffffffu;
      if (lane < 16) {
        const int fragment = lane >> 2;
        const int ri = lane & 3;
        const int row = (warp >> 2) * wm_eff + fragment * 16 + (warp & 3) * 4 + ri;
        const int fragments = wm_eff / 16;
        if (fragment < fragments && row < m_active)
          scatter_item = __ldg(reinterpret_cast<const unsigned int*>(src_info_ptr)
                               + static_cast<long long>(global_mb) * 256 + row);
      }

      float c_0_0[8];
      float c_0_1[8];
      float c_0_2[8];
      float c_0_3[8];
      float c_1_0[8];
      float c_1_1[8];
      float c_1_2[8];
      float c_1_3[8];
      float c_2_0[8];
      float c_2_1[8];
      float c_2_2[8];
      float c_2_3[8];
      float c_3_0[8];
      float c_3_1[8];
      float c_3_2[8];
      float c_3_3[8];
      unsigned int a0_0_0, a0_0_1, a0_0_2, a0_0_3;
      unsigned int a0_1_0, a0_1_1, a0_1_2, a0_1_3;
      unsigned int a0_2_0, a0_2_1, a0_2_2, a0_2_3;
      unsigned int a0_3_0, a0_3_1, a0_3_2, a0_3_3;
      unsigned int b0_0_0, b0_0_1, b0_0_2, b0_0_3;
      unsigned int b0_1_0, b0_1_1, b0_1_2, b0_1_3;
      unsigned int b0_2_0, b0_2_1, b0_2_2, b0_2_3;
      unsigned int b0_3_0, b0_3_1, b0_3_2, b0_3_3;
      unsigned int a1_0_0, a1_0_1, a1_0_2, a1_0_3;
      unsigned int a1_1_0, a1_1_1, a1_1_2, a1_1_3;
      unsigned int a1_2_0, a1_2_1, a1_2_2, a1_2_3;
      unsigned int a1_3_0, a1_3_1, a1_3_2, a1_3_3;
      unsigned int b1_0_0, b1_0_1, b1_0_2, b1_0_3;
      unsigned int b1_1_0, b1_1_1, b1_1_2, b1_1_3;
      unsigned int b1_2_0, b1_2_1, b1_2_2, b1_2_3;
      unsigned int b1_3_0, b1_3_1, b1_3_2, b1_3_3;
      unsigned int rSFA_0, rSFA_1;
      unsigned int rSFB_0, rSFB_1;

      if (!pipe_hot) {
        stg = 0;
        sa_cur = sa_base_cur;
        sb_cur = sb_base_16b;
        ssfa_cur = ssfa_base_cur;
        ssfb_cur = ssfb_base_b;
        #pragma unroll
        for (int stg_p = 0; stg_p < 3; ++stg_p) {
          if (stg_p < k_tiles) issue_stage(stg_p, stg_p, w_e, wsf_e, a_base, asf_base, m_active, n0, pln_sa, need_wait1, false, global_mb);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __ppu_barrier_sync(0, 512, 1);
      } else {
        sa_cur = sa_base_cur + static_cast<unsigned int>(stg * 2048);
        ssfa_cur = ssfa_base_cur + static_cast<unsigned int>(stg * 2176);
      }
      if (is_quarter_m) {


            if (k_tiles == 0) {
                      c_0_0[0]=0.f; c_0_0[1]=0.f; c_0_0[2]=0.f; c_0_0[3]=0.f; c_0_0[4]=0.f; c_0_0[5]=0.f; c_0_0[6]=0.f; c_0_0[7]=0.f;
      c_0_1[0]=0.f; c_0_1[1]=0.f; c_0_1[2]=0.f; c_0_1[3]=0.f; c_0_1[4]=0.f; c_0_1[5]=0.f; c_0_1[6]=0.f; c_0_1[7]=0.f;
      c_0_2[0]=0.f; c_0_2[1]=0.f; c_0_2[2]=0.f; c_0_2[3]=0.f; c_0_2[4]=0.f; c_0_2[5]=0.f; c_0_2[6]=0.f; c_0_2[7]=0.f;
      c_0_3[0]=0.f; c_0_3[1]=0.f; c_0_3[2]=0.f; c_0_3[3]=0.f; c_0_3[4]=0.f; c_0_3[5]=0.f; c_0_3[6]=0.f; c_0_3[7]=0.f;
      c_1_0[0]=0.f; c_1_0[1]=0.f; c_1_0[2]=0.f; c_1_0[3]=0.f; c_1_0[4]=0.f; c_1_0[5]=0.f; c_1_0[6]=0.f; c_1_0[7]=0.f;
      c_1_1[0]=0.f; c_1_1[1]=0.f; c_1_1[2]=0.f; c_1_1[3]=0.f; c_1_1[4]=0.f; c_1_1[5]=0.f; c_1_1[6]=0.f; c_1_1[7]=0.f;
      c_1_2[0]=0.f; c_1_2[1]=0.f; c_1_2[2]=0.f; c_1_2[3]=0.f; c_1_2[4]=0.f; c_1_2[5]=0.f; c_1_2[6]=0.f; c_1_2[7]=0.f;
      c_1_3[0]=0.f; c_1_3[1]=0.f; c_1_3[2]=0.f; c_1_3[3]=0.f; c_1_3[4]=0.f; c_1_3[5]=0.f; c_1_3[6]=0.f; c_1_3[7]=0.f;
      c_2_0[0]=0.f; c_2_0[1]=0.f; c_2_0[2]=0.f; c_2_0[3]=0.f; c_2_0[4]=0.f; c_2_0[5]=0.f; c_2_0[6]=0.f; c_2_0[7]=0.f;
      c_2_1[0]=0.f; c_2_1[1]=0.f; c_2_1[2]=0.f; c_2_1[3]=0.f; c_2_1[4]=0.f; c_2_1[5]=0.f; c_2_1[6]=0.f; c_2_1[7]=0.f;
      c_2_2[0]=0.f; c_2_2[1]=0.f; c_2_2[2]=0.f; c_2_2[3]=0.f; c_2_2[4]=0.f; c_2_2[5]=0.f; c_2_2[6]=0.f; c_2_2[7]=0.f;
      c_2_3[0]=0.f; c_2_3[1]=0.f; c_2_3[2]=0.f; c_2_3[3]=0.f; c_2_3[4]=0.f; c_2_3[5]=0.f; c_2_3[6]=0.f; c_2_3[7]=0.f;
      c_3_0[0]=0.f; c_3_0[1]=0.f; c_3_0[2]=0.f; c_3_0[3]=0.f; c_3_0[4]=0.f; c_3_0[5]=0.f; c_3_0[6]=0.f; c_3_0[7]=0.f;
      c_3_1[0]=0.f; c_3_1[1]=0.f; c_3_1[2]=0.f; c_3_1[3]=0.f; c_3_1[4]=0.f; c_3_1[5]=0.f; c_3_1[6]=0.f; c_3_1[7]=0.f;
      c_3_2[0]=0.f; c_3_2[1]=0.f; c_3_2[2]=0.f; c_3_2[3]=0.f; c_3_2[4]=0.f; c_3_2[5]=0.f; c_3_2[6]=0.f; c_3_2[7]=0.f;
      c_3_3[0]=0.f; c_3_3[1]=0.f; c_3_3[2]=0.f; c_3_3[3]=0.f; c_3_3[4]=0.f; c_3_3[5]=0.f; c_3_3[6]=0.f; c_3_3[7]=0.f;
            } else {
                        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 0u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 128u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 256u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 384u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 0u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 0u) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 0u) : "memory");
                        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 2u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 0, 0;" : "=&f"(c_0_0[0]),"=&f"(c_0_0[1]),"=&f"(c_0_0[2]),"=&f"(c_0_0[3]),"=&f"(c_0_0[4]),"=&f"(c_0_0[5]),"=&f"(c_0_0[6]),"=&f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 130u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 258u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 1, 0;" : "=&f"(c_0_1[0]),"=&f"(c_0_1[1]),"=&f"(c_0_1[2]),"=&f"(c_0_1[3]),"=&f"(c_0_1[4]),"=&f"(c_0_1[5]),"=&f"(c_0_1[6]),"=&f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 386u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 2u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 2, 0;" : "=&f"(c_0_2[0]),"=&f"(c_0_2[1]),"=&f"(c_0_2[2]),"=&f"(c_0_2[3]),"=&f"(c_0_2[4]),"=&f"(c_0_2[5]),"=&f"(c_0_2[6]),"=&f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 128u) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 3, 0;" : "=&f"(c_0_3[0]),"=&f"(c_0_3[1]),"=&f"(c_0_3[2]),"=&f"(c_0_3[3]),"=&f"(c_0_3[4]),"=&f"(c_0_3[5]),"=&f"(c_0_3[6]),"=&f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
                #pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                            asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 4u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 132u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 260u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 388u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 4u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 256u) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 256u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 6u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 134u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 262u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 390u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 6u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 384u) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 384u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
                            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __ppu_barrier_sync(0, 512, 1);
        const bool is_cur_k = (kt + 3 < k_tiles);
        if (is_cur_k || overlap_next) {
          const int kt_arg = is_cur_k ? (kt + 3) : (kt + 3 - k_tiles);
          issue_stage(kt_arg, stg,
                      is_cur_k ? w_e : nxt_w_e,
                      is_cur_k ? wsf_e : nxt_wsf_e,
                      is_cur_k ? a_base : nxt_a_base,
                      is_cur_k ? asf_base : nxt_asf_base,
                      is_cur_k ? m_active : nxt_m_active,
                      is_cur_k ? n0 : nxt_n0,
                      is_cur_k ? pln_sa : nxt_pln_sa,
                      false,
                      is_cur_k ? need_wait2 : false,
                      is_cur_k ? global_mb : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (stg == 2) {
          stg = 0;
          sa_cur = sa_base_cur;
          sb_cur = sb_base_16b;
          ssfa_cur = ssfa_base_cur;
          ssfb_cur = ssfb_base_b;
        } else {
          ++stg;
          sa_cur += 2048u;
          sb_cur += 2048u;
          ssfa_cur += 2176u;
          ssfb_cur += 2176u;
        }
                            asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 0u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 128u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 256u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 384u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 0u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 0u) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 0u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
                    if (kt + 1 < k_tiles) {         asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 2u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 130u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 258u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 386u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 2u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 128u) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0)); }
                }
            }

      } else if (is_half_m) {


            if (k_tiles == 0) {
                      c_0_0[0]=0.f; c_0_0[1]=0.f; c_0_0[2]=0.f; c_0_0[3]=0.f; c_0_0[4]=0.f; c_0_0[5]=0.f; c_0_0[6]=0.f; c_0_0[7]=0.f;
      c_0_1[0]=0.f; c_0_1[1]=0.f; c_0_1[2]=0.f; c_0_1[3]=0.f; c_0_1[4]=0.f; c_0_1[5]=0.f; c_0_1[6]=0.f; c_0_1[7]=0.f;
      c_0_2[0]=0.f; c_0_2[1]=0.f; c_0_2[2]=0.f; c_0_2[3]=0.f; c_0_2[4]=0.f; c_0_2[5]=0.f; c_0_2[6]=0.f; c_0_2[7]=0.f;
      c_0_3[0]=0.f; c_0_3[1]=0.f; c_0_3[2]=0.f; c_0_3[3]=0.f; c_0_3[4]=0.f; c_0_3[5]=0.f; c_0_3[6]=0.f; c_0_3[7]=0.f;
      c_1_0[0]=0.f; c_1_0[1]=0.f; c_1_0[2]=0.f; c_1_0[3]=0.f; c_1_0[4]=0.f; c_1_0[5]=0.f; c_1_0[6]=0.f; c_1_0[7]=0.f;
      c_1_1[0]=0.f; c_1_1[1]=0.f; c_1_1[2]=0.f; c_1_1[3]=0.f; c_1_1[4]=0.f; c_1_1[5]=0.f; c_1_1[6]=0.f; c_1_1[7]=0.f;
      c_1_2[0]=0.f; c_1_2[1]=0.f; c_1_2[2]=0.f; c_1_2[3]=0.f; c_1_2[4]=0.f; c_1_2[5]=0.f; c_1_2[6]=0.f; c_1_2[7]=0.f;
      c_1_3[0]=0.f; c_1_3[1]=0.f; c_1_3[2]=0.f; c_1_3[3]=0.f; c_1_3[4]=0.f; c_1_3[5]=0.f; c_1_3[6]=0.f; c_1_3[7]=0.f;
      c_2_0[0]=0.f; c_2_0[1]=0.f; c_2_0[2]=0.f; c_2_0[3]=0.f; c_2_0[4]=0.f; c_2_0[5]=0.f; c_2_0[6]=0.f; c_2_0[7]=0.f;
      c_2_1[0]=0.f; c_2_1[1]=0.f; c_2_1[2]=0.f; c_2_1[3]=0.f; c_2_1[4]=0.f; c_2_1[5]=0.f; c_2_1[6]=0.f; c_2_1[7]=0.f;
      c_2_2[0]=0.f; c_2_2[1]=0.f; c_2_2[2]=0.f; c_2_2[3]=0.f; c_2_2[4]=0.f; c_2_2[5]=0.f; c_2_2[6]=0.f; c_2_2[7]=0.f;
      c_2_3[0]=0.f; c_2_3[1]=0.f; c_2_3[2]=0.f; c_2_3[3]=0.f; c_2_3[4]=0.f; c_2_3[5]=0.f; c_2_3[6]=0.f; c_2_3[7]=0.f;
      c_3_0[0]=0.f; c_3_0[1]=0.f; c_3_0[2]=0.f; c_3_0[3]=0.f; c_3_0[4]=0.f; c_3_0[5]=0.f; c_3_0[6]=0.f; c_3_0[7]=0.f;
      c_3_1[0]=0.f; c_3_1[1]=0.f; c_3_1[2]=0.f; c_3_1[3]=0.f; c_3_1[4]=0.f; c_3_1[5]=0.f; c_3_1[6]=0.f; c_3_1[7]=0.f;
      c_3_2[0]=0.f; c_3_2[1]=0.f; c_3_2[2]=0.f; c_3_2[3]=0.f; c_3_2[4]=0.f; c_3_2[5]=0.f; c_3_2[6]=0.f; c_3_2[7]=0.f;
      c_3_3[0]=0.f; c_3_3[1]=0.f; c_3_3[2]=0.f; c_3_3[3]=0.f; c_3_3[4]=0.f; c_3_3[5]=0.f; c_3_3[6]=0.f; c_3_3[7]=0.f;
            } else {
                        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 0u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 128u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 256u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 384u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 0u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 128u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 0u) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 0u) : "memory");
                        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 0, 0;" : "=&f"(c_0_0[0]),"=&f"(c_0_0[1]),"=&f"(c_0_0[2]),"=&f"(c_0_0[3]),"=&f"(c_0_0[4]),"=&f"(c_0_0[5]),"=&f"(c_0_0[6]),"=&f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 2u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 0, 0;" : "=&f"(c_1_0[0]),"=&f"(c_1_0[1]),"=&f"(c_1_0[2]),"=&f"(c_1_0[3]),"=&f"(c_1_0[4]),"=&f"(c_1_0[5]),"=&f"(c_1_0[6]),"=&f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 130u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 1, 0;" : "=&f"(c_1_1[0]),"=&f"(c_1_1[1]),"=&f"(c_1_1[2]),"=&f"(c_1_1[3]),"=&f"(c_1_1[4]),"=&f"(c_1_1[5]),"=&f"(c_1_1[6]),"=&f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 258u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 1, 0;" : "=&f"(c_0_1[0]),"=&f"(c_0_1[1]),"=&f"(c_0_1[2]),"=&f"(c_0_1[3]),"=&f"(c_0_1[4]),"=&f"(c_0_1[5]),"=&f"(c_0_1[6]),"=&f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 386u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 2, 0;" : "=&f"(c_0_2[0]),"=&f"(c_0_2[1]),"=&f"(c_0_2[2]),"=&f"(c_0_2[3]),"=&f"(c_0_2[4]),"=&f"(c_0_2[5]),"=&f"(c_0_2[6]),"=&f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 2u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 2, 0;" : "=&f"(c_1_2[0]),"=&f"(c_1_2[1]),"=&f"(c_1_2[2]),"=&f"(c_1_2[3]),"=&f"(c_1_2[4]),"=&f"(c_1_2[5]),"=&f"(c_1_2[6]),"=&f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 130u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 3, 0;" : "=&f"(c_1_3[0]),"=&f"(c_1_3[1]),"=&f"(c_1_3[2]),"=&f"(c_1_3[3]),"=&f"(c_1_3[4]),"=&f"(c_1_3[5]),"=&f"(c_1_3[6]),"=&f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 3, 0;" : "=&f"(c_0_3[0]),"=&f"(c_0_3[1]),"=&f"(c_0_3[2]),"=&f"(c_0_3[3]),"=&f"(c_0_3[4]),"=&f"(c_0_3[5]),"=&f"(c_0_3[6]),"=&f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 128u) : "memory");
                #pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                            asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 4u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 132u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 260u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 388u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 4u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 132u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 256u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 256u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 6u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 134u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 262u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 390u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 6u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 134u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 384u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 384u) : "memory");
                            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __ppu_barrier_sync(0, 512, 1);
        const bool is_cur_k = (kt + 3 < k_tiles);
        if (is_cur_k || overlap_next) {
          const int kt_arg = is_cur_k ? (kt + 3) : (kt + 3 - k_tiles);
          issue_stage(kt_arg, stg,
                      is_cur_k ? w_e : nxt_w_e,
                      is_cur_k ? wsf_e : nxt_wsf_e,
                      is_cur_k ? a_base : nxt_a_base,
                      is_cur_k ? asf_base : nxt_asf_base,
                      is_cur_k ? m_active : nxt_m_active,
                      is_cur_k ? n0 : nxt_n0,
                      is_cur_k ? pln_sa : nxt_pln_sa,
                      false,
                      is_cur_k ? need_wait2 : false,
                      is_cur_k ? global_mb : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (stg == 2) {
          stg = 0;
          sa_cur = sa_base_cur;
          sb_cur = sb_base_16b;
          ssfa_cur = ssfa_base_cur;
          ssfb_cur = ssfb_base_b;
        } else {
          ++stg;
          sa_cur += 2048u;
          sb_cur += 2048u;
          ssfa_cur += 2176u;
          ssfb_cur += 2176u;
        }
                            asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 0u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 128u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 256u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 384u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 0u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 128u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 0u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 0u) : "memory");
                    if (kt + 1 < k_tiles) {         asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 2u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 130u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 258u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 386u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 2u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 130u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 128u) : "memory"); }
                }
            }

      } else if (m_active <= 192) {


            if (k_tiles == 0) {
                      c_0_0[0]=0.f; c_0_0[1]=0.f; c_0_0[2]=0.f; c_0_0[3]=0.f; c_0_0[4]=0.f; c_0_0[5]=0.f; c_0_0[6]=0.f; c_0_0[7]=0.f;
      c_0_1[0]=0.f; c_0_1[1]=0.f; c_0_1[2]=0.f; c_0_1[3]=0.f; c_0_1[4]=0.f; c_0_1[5]=0.f; c_0_1[6]=0.f; c_0_1[7]=0.f;
      c_0_2[0]=0.f; c_0_2[1]=0.f; c_0_2[2]=0.f; c_0_2[3]=0.f; c_0_2[4]=0.f; c_0_2[5]=0.f; c_0_2[6]=0.f; c_0_2[7]=0.f;
      c_0_3[0]=0.f; c_0_3[1]=0.f; c_0_3[2]=0.f; c_0_3[3]=0.f; c_0_3[4]=0.f; c_0_3[5]=0.f; c_0_3[6]=0.f; c_0_3[7]=0.f;
      c_1_0[0]=0.f; c_1_0[1]=0.f; c_1_0[2]=0.f; c_1_0[3]=0.f; c_1_0[4]=0.f; c_1_0[5]=0.f; c_1_0[6]=0.f; c_1_0[7]=0.f;
      c_1_1[0]=0.f; c_1_1[1]=0.f; c_1_1[2]=0.f; c_1_1[3]=0.f; c_1_1[4]=0.f; c_1_1[5]=0.f; c_1_1[6]=0.f; c_1_1[7]=0.f;
      c_1_2[0]=0.f; c_1_2[1]=0.f; c_1_2[2]=0.f; c_1_2[3]=0.f; c_1_2[4]=0.f; c_1_2[5]=0.f; c_1_2[6]=0.f; c_1_2[7]=0.f;
      c_1_3[0]=0.f; c_1_3[1]=0.f; c_1_3[2]=0.f; c_1_3[3]=0.f; c_1_3[4]=0.f; c_1_3[5]=0.f; c_1_3[6]=0.f; c_1_3[7]=0.f;
      c_2_0[0]=0.f; c_2_0[1]=0.f; c_2_0[2]=0.f; c_2_0[3]=0.f; c_2_0[4]=0.f; c_2_0[5]=0.f; c_2_0[6]=0.f; c_2_0[7]=0.f;
      c_2_1[0]=0.f; c_2_1[1]=0.f; c_2_1[2]=0.f; c_2_1[3]=0.f; c_2_1[4]=0.f; c_2_1[5]=0.f; c_2_1[6]=0.f; c_2_1[7]=0.f;
      c_2_2[0]=0.f; c_2_2[1]=0.f; c_2_2[2]=0.f; c_2_2[3]=0.f; c_2_2[4]=0.f; c_2_2[5]=0.f; c_2_2[6]=0.f; c_2_2[7]=0.f;
      c_2_3[0]=0.f; c_2_3[1]=0.f; c_2_3[2]=0.f; c_2_3[3]=0.f; c_2_3[4]=0.f; c_2_3[5]=0.f; c_2_3[6]=0.f; c_2_3[7]=0.f;
      c_3_0[0]=0.f; c_3_0[1]=0.f; c_3_0[2]=0.f; c_3_0[3]=0.f; c_3_0[4]=0.f; c_3_0[5]=0.f; c_3_0[6]=0.f; c_3_0[7]=0.f;
      c_3_1[0]=0.f; c_3_1[1]=0.f; c_3_1[2]=0.f; c_3_1[3]=0.f; c_3_1[4]=0.f; c_3_1[5]=0.f; c_3_1[6]=0.f; c_3_1[7]=0.f;
      c_3_2[0]=0.f; c_3_2[1]=0.f; c_3_2[2]=0.f; c_3_2[3]=0.f; c_3_2[4]=0.f; c_3_2[5]=0.f; c_3_2[6]=0.f; c_3_2[7]=0.f;
      c_3_3[0]=0.f; c_3_3[1]=0.f; c_3_3[2]=0.f; c_3_3[3]=0.f; c_3_3[4]=0.f; c_3_3[5]=0.f; c_3_3[6]=0.f; c_3_3[7]=0.f;
            } else {
                        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 0u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 128u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 256u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 384u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 0u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 128u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_2_0), "=r"(a0_2_1), "=r"(a0_2_2), "=r"(a0_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 256u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 0u) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 0u) : "memory");
                        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 0, 0;" : "=&f"(c_0_0[0]),"=&f"(c_0_0[1]),"=&f"(c_0_0[2]),"=&f"(c_0_0[3]),"=&f"(c_0_0[4]),"=&f"(c_0_0[5]),"=&f"(c_0_0[6]),"=&f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 0, 0;" : "=&f"(c_1_0[0]),"=&f"(c_1_0[1]),"=&f"(c_1_0[2]),"=&f"(c_1_0[3]),"=&f"(c_1_0[4]),"=&f"(c_1_0[5]),"=&f"(c_1_0[6]),"=&f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 0, 0;" : "=&f"(c_2_0[0]),"=&f"(c_2_0[1]),"=&f"(c_2_0[2]),"=&f"(c_2_0[3]),"=&f"(c_2_0[4]),"=&f"(c_2_0[5]),"=&f"(c_2_0[6]),"=&f"(c_2_0[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 1, 0;" : "=&f"(c_2_1[0]),"=&f"(c_2_1[1]),"=&f"(c_2_1[2]),"=&f"(c_2_1[3]),"=&f"(c_2_1[4]),"=&f"(c_2_1[5]),"=&f"(c_2_1[6]),"=&f"(c_2_1[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 2u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 1, 0;" : "=&f"(c_1_1[0]),"=&f"(c_1_1[1]),"=&f"(c_1_1[2]),"=&f"(c_1_1[3]),"=&f"(c_1_1[4]),"=&f"(c_1_1[5]),"=&f"(c_1_1[6]),"=&f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 130u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 1, 0;" : "=&f"(c_0_1[0]),"=&f"(c_0_1[1]),"=&f"(c_0_1[2]),"=&f"(c_0_1[3]),"=&f"(c_0_1[4]),"=&f"(c_0_1[5]),"=&f"(c_0_1[6]),"=&f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 258u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 2, 0;" : "=&f"(c_0_2[0]),"=&f"(c_0_2[1]),"=&f"(c_0_2[2]),"=&f"(c_0_2[3]),"=&f"(c_0_2[4]),"=&f"(c_0_2[5]),"=&f"(c_0_2[6]),"=&f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 386u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 2, 0;" : "=&f"(c_1_2[0]),"=&f"(c_1_2[1]),"=&f"(c_1_2[2]),"=&f"(c_1_2[3]),"=&f"(c_1_2[4]),"=&f"(c_1_2[5]),"=&f"(c_1_2[6]),"=&f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 2u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 2, 0;" : "=&f"(c_2_2[0]),"=&f"(c_2_2[1]),"=&f"(c_2_2[2]),"=&f"(c_2_2[3]),"=&f"(c_2_2[4]),"=&f"(c_2_2[5]),"=&f"(c_2_2[6]),"=&f"(c_2_2[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 130u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 3, 0;" : "=&f"(c_2_3[0]),"=&f"(c_2_3[1]),"=&f"(c_2_3[2]),"=&f"(c_2_3[3]),"=&f"(c_2_3[4]),"=&f"(c_2_3[5]),"=&f"(c_2_3[6]),"=&f"(c_2_3[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_2_0), "=r"(a1_2_1), "=r"(a1_2_2), "=r"(a1_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 258u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 3, 0;" : "=&f"(c_1_3[0]),"=&f"(c_1_3[1]),"=&f"(c_1_3[2]),"=&f"(c_1_3[3]),"=&f"(c_1_3[4]),"=&f"(c_1_3[5]),"=&f"(c_1_3[6]),"=&f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 3, 0;" : "=&f"(c_0_3[0]),"=&f"(c_0_3[1]),"=&f"(c_0_3[2]),"=&f"(c_0_3[3]),"=&f"(c_0_3[4]),"=&f"(c_0_3[5]),"=&f"(c_0_3[6]),"=&f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 128u) : "memory");
                #pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                            asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 4u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 132u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 260u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 388u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 4u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 132u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_2_0), "=r"(a0_2_1), "=r"(a0_2_2), "=r"(a0_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 260u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 256u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 256u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 6u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 134u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 262u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 390u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 6u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 134u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_2_0), "=r"(a1_2_1), "=r"(a1_2_2), "=r"(a1_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 262u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 384u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 384u) : "memory");
                            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __ppu_barrier_sync(0, 512, 1);
        const bool is_cur_k = (kt + 3 < k_tiles);
        if (is_cur_k || overlap_next) {
          const int kt_arg = is_cur_k ? (kt + 3) : (kt + 3 - k_tiles);
          issue_stage(kt_arg, stg,
                      is_cur_k ? w_e : nxt_w_e,
                      is_cur_k ? wsf_e : nxt_wsf_e,
                      is_cur_k ? a_base : nxt_a_base,
                      is_cur_k ? asf_base : nxt_asf_base,
                      is_cur_k ? m_active : nxt_m_active,
                      is_cur_k ? n0 : nxt_n0,
                      is_cur_k ? pln_sa : nxt_pln_sa,
                      false,
                      is_cur_k ? need_wait2 : false,
                      is_cur_k ? global_mb : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (stg == 2) {
          stg = 0;
          sa_cur = sa_base_cur;
          sb_cur = sb_base_16b;
          ssfa_cur = ssfa_base_cur;
          ssfb_cur = ssfb_base_b;
        } else {
          ++stg;
          sa_cur += 2048u;
          sb_cur += 2048u;
          ssfa_cur += 2176u;
          ssfb_cur += 2176u;
        }
                            asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 0u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 128u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 256u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 384u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 0u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 128u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_2_0), "=r"(a0_2_1), "=r"(a0_2_2), "=r"(a0_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 256u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 0u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 0u) : "memory");
                    if (kt + 1 < k_tiles) {         asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 2u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 130u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 258u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 386u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 2u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 130u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_2_0), "=r"(a1_2_1), "=r"(a1_2_2), "=r"(a1_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 258u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 128u) : "memory"); }
                }
            }

      } else {


            if (k_tiles == 0) {
                      c_0_0[0]=0.f; c_0_0[1]=0.f; c_0_0[2]=0.f; c_0_0[3]=0.f; c_0_0[4]=0.f; c_0_0[5]=0.f; c_0_0[6]=0.f; c_0_0[7]=0.f;
      c_0_1[0]=0.f; c_0_1[1]=0.f; c_0_1[2]=0.f; c_0_1[3]=0.f; c_0_1[4]=0.f; c_0_1[5]=0.f; c_0_1[6]=0.f; c_0_1[7]=0.f;
      c_0_2[0]=0.f; c_0_2[1]=0.f; c_0_2[2]=0.f; c_0_2[3]=0.f; c_0_2[4]=0.f; c_0_2[5]=0.f; c_0_2[6]=0.f; c_0_2[7]=0.f;
      c_0_3[0]=0.f; c_0_3[1]=0.f; c_0_3[2]=0.f; c_0_3[3]=0.f; c_0_3[4]=0.f; c_0_3[5]=0.f; c_0_3[6]=0.f; c_0_3[7]=0.f;
      c_1_0[0]=0.f; c_1_0[1]=0.f; c_1_0[2]=0.f; c_1_0[3]=0.f; c_1_0[4]=0.f; c_1_0[5]=0.f; c_1_0[6]=0.f; c_1_0[7]=0.f;
      c_1_1[0]=0.f; c_1_1[1]=0.f; c_1_1[2]=0.f; c_1_1[3]=0.f; c_1_1[4]=0.f; c_1_1[5]=0.f; c_1_1[6]=0.f; c_1_1[7]=0.f;
      c_1_2[0]=0.f; c_1_2[1]=0.f; c_1_2[2]=0.f; c_1_2[3]=0.f; c_1_2[4]=0.f; c_1_2[5]=0.f; c_1_2[6]=0.f; c_1_2[7]=0.f;
      c_1_3[0]=0.f; c_1_3[1]=0.f; c_1_3[2]=0.f; c_1_3[3]=0.f; c_1_3[4]=0.f; c_1_3[5]=0.f; c_1_3[6]=0.f; c_1_3[7]=0.f;
      c_2_0[0]=0.f; c_2_0[1]=0.f; c_2_0[2]=0.f; c_2_0[3]=0.f; c_2_0[4]=0.f; c_2_0[5]=0.f; c_2_0[6]=0.f; c_2_0[7]=0.f;
      c_2_1[0]=0.f; c_2_1[1]=0.f; c_2_1[2]=0.f; c_2_1[3]=0.f; c_2_1[4]=0.f; c_2_1[5]=0.f; c_2_1[6]=0.f; c_2_1[7]=0.f;
      c_2_2[0]=0.f; c_2_2[1]=0.f; c_2_2[2]=0.f; c_2_2[3]=0.f; c_2_2[4]=0.f; c_2_2[5]=0.f; c_2_2[6]=0.f; c_2_2[7]=0.f;
      c_2_3[0]=0.f; c_2_3[1]=0.f; c_2_3[2]=0.f; c_2_3[3]=0.f; c_2_3[4]=0.f; c_2_3[5]=0.f; c_2_3[6]=0.f; c_2_3[7]=0.f;
      c_3_0[0]=0.f; c_3_0[1]=0.f; c_3_0[2]=0.f; c_3_0[3]=0.f; c_3_0[4]=0.f; c_3_0[5]=0.f; c_3_0[6]=0.f; c_3_0[7]=0.f;
      c_3_1[0]=0.f; c_3_1[1]=0.f; c_3_1[2]=0.f; c_3_1[3]=0.f; c_3_1[4]=0.f; c_3_1[5]=0.f; c_3_1[6]=0.f; c_3_1[7]=0.f;
      c_3_2[0]=0.f; c_3_2[1]=0.f; c_3_2[2]=0.f; c_3_2[3]=0.f; c_3_2[4]=0.f; c_3_2[5]=0.f; c_3_2[6]=0.f; c_3_2[7]=0.f;
      c_3_3[0]=0.f; c_3_3[1]=0.f; c_3_3[2]=0.f; c_3_3[3]=0.f; c_3_3[4]=0.f; c_3_3[5]=0.f; c_3_3[6]=0.f; c_3_3[7]=0.f;
            } else {
                        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 0u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 128u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 256u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 384u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 0u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 128u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_2_0), "=r"(a0_2_1), "=r"(a0_2_2), "=r"(a0_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 256u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_3_0), "=r"(a0_3_1), "=r"(a0_3_2), "=r"(a0_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 384u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 0u) : "memory");
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 0u) : "memory");
                        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 0, 0;" : "=&f"(c_0_0[0]),"=&f"(c_0_0[1]),"=&f"(c_0_0[2]),"=&f"(c_0_0[3]),"=&f"(c_0_0[4]),"=&f"(c_0_0[5]),"=&f"(c_0_0[6]),"=&f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 0, 0;" : "=&f"(c_1_0[0]),"=&f"(c_1_0[1]),"=&f"(c_1_0[2]),"=&f"(c_1_0[3]),"=&f"(c_1_0[4]),"=&f"(c_1_0[5]),"=&f"(c_1_0[6]),"=&f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 0, 0;" : "=&f"(c_2_0[0]),"=&f"(c_2_0[1]),"=&f"(c_2_0[2]),"=&f"(c_2_0[3]),"=&f"(c_2_0[4]),"=&f"(c_2_0[5]),"=&f"(c_2_0[6]),"=&f"(c_2_0[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 3, 0, 0;" : "=&f"(c_3_0[0]),"=&f"(c_3_0[1]),"=&f"(c_3_0[2]),"=&f"(c_3_0[3]),"=&f"(c_3_0[4]),"=&f"(c_3_0[5]),"=&f"(c_3_0[6]),"=&f"(c_3_0[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 3, 1, 0;" : "=&f"(c_3_1[0]),"=&f"(c_3_1[1]),"=&f"(c_3_1[2]),"=&f"(c_3_1[3]),"=&f"(c_3_1[4]),"=&f"(c_3_1[5]),"=&f"(c_3_1[6]),"=&f"(c_3_1[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 2u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 1, 0;" : "=&f"(c_2_1[0]),"=&f"(c_2_1[1]),"=&f"(c_2_1[2]),"=&f"(c_2_1[3]),"=&f"(c_2_1[4]),"=&f"(c_2_1[5]),"=&f"(c_2_1[6]),"=&f"(c_2_1[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 130u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 1, 0;" : "=&f"(c_1_1[0]),"=&f"(c_1_1[1]),"=&f"(c_1_1[2]),"=&f"(c_1_1[3]),"=&f"(c_1_1[4]),"=&f"(c_1_1[5]),"=&f"(c_1_1[6]),"=&f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 258u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 1, 0;" : "=&f"(c_0_1[0]),"=&f"(c_0_1[1]),"=&f"(c_0_1[2]),"=&f"(c_0_1[3]),"=&f"(c_0_1[4]),"=&f"(c_0_1[5]),"=&f"(c_0_1[6]),"=&f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 386u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 2, 0;" : "=&f"(c_0_2[0]),"=&f"(c_0_2[1]),"=&f"(c_0_2[2]),"=&f"(c_0_2[3]),"=&f"(c_0_2[4]),"=&f"(c_0_2[5]),"=&f"(c_0_2[6]),"=&f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 2u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 2, 0;" : "=&f"(c_1_2[0]),"=&f"(c_1_2[1]),"=&f"(c_1_2[2]),"=&f"(c_1_2[3]),"=&f"(c_1_2[4]),"=&f"(c_1_2[5]),"=&f"(c_1_2[6]),"=&f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 130u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 2, 0;" : "=&f"(c_2_2[0]),"=&f"(c_2_2[1]),"=&f"(c_2_2[2]),"=&f"(c_2_2[3]),"=&f"(c_2_2[4]),"=&f"(c_2_2[5]),"=&f"(c_2_2[6]),"=&f"(c_2_2[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_2_0), "=r"(a1_2_1), "=r"(a1_2_2), "=r"(a1_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 258u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 3, 2, 0;" : "=&f"(c_3_2[0]),"=&f"(c_3_2[1]),"=&f"(c_3_2[2]),"=&f"(c_3_2[3]),"=&f"(c_3_2[4]),"=&f"(c_3_2[5]),"=&f"(c_3_2[6]),"=&f"(c_3_2[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_3_0), "=r"(a1_3_1), "=r"(a1_3_2), "=r"(a1_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 386u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 3, 3, 0;" : "=&f"(c_3_3[0]),"=&f"(c_3_3[1]),"=&f"(c_3_3[2]),"=&f"(c_3_3[3]),"=&f"(c_3_3[4]),"=&f"(c_3_3[5]),"=&f"(c_3_3[6]),"=&f"(c_3_3[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 2, 3, 0;" : "=&f"(c_2_3[0]),"=&f"(c_2_3[1]),"=&f"(c_2_3[2]),"=&f"(c_2_3[3]),"=&f"(c_2_3[4]),"=&f"(c_2_3[5]),"=&f"(c_2_3[6]),"=&f"(c_2_3[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 1, 3, 0;" : "=&f"(c_1_3[0]),"=&f"(c_1_3[1]),"=&f"(c_1_3[2]),"=&f"(c_1_3[3]),"=&f"(c_1_3[4]),"=&f"(c_1_3[5]),"=&f"(c_1_3[6]),"=&f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%18,%18,%18,%18,%18,%18,%18,%18}, {%16,%17}, 0, 3, 0;" : "=&f"(c_0_3[0]),"=&f"(c_0_3[1]),"=&f"(c_0_3[2]),"=&f"(c_0_3[3]),"=&f"(c_0_3[4]),"=&f"(c_0_3[5]),"=&f"(c_0_3[6]),"=&f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0),"f"(0.0f));
                #pragma unroll 1
                for (int kt = 0; kt < k_tiles; ++kt) {
                            asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 0, 0;" : "+f"(c_3_0[0]),"+f"(c_3_0[1]),"+f"(c_3_0[2]),"+f"(c_3_0[3]),"+f"(c_3_0[4]),"+f"(c_3_0[5]),"+f"(c_3_0[6]),"+f"(c_3_0[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 1, 0;" : "+f"(c_3_1[0]),"+f"(c_3_1[1]),"+f"(c_3_1[2]),"+f"(c_3_1[3]),"+f"(c_3_1[4]),"+f"(c_3_1[5]),"+f"(c_3_1[6]),"+f"(c_3_1[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 4u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 132u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 260u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 388u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 4u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 132u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_2_0), "=r"(a0_2_1), "=r"(a0_2_2), "=r"(a0_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 260u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 2, 0;" : "+f"(c_3_2[0]),"+f"(c_3_2[1]),"+f"(c_3_2[2]),"+f"(c_3_2[3]),"+f"(c_3_2[4]),"+f"(c_3_2[5]),"+f"(c_3_2[6]),"+f"(c_3_2[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_3_0), "=r"(a0_3_1), "=r"(a0_3_2), "=r"(a0_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 388u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 3, 0;" : "+f"(c_3_3[0]),"+f"(c_3_3[1]),"+f"(c_3_3[2]),"+f"(c_3_3[3]),"+f"(c_3_3[4]),"+f"(c_3_3[5]),"+f"(c_3_3[6]),"+f"(c_3_3[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 256u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 256u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 0, 0;" : "+f"(c_3_0[0]),"+f"(c_3_0[1]),"+f"(c_3_0[2]),"+f"(c_3_0[3]),"+f"(c_3_0[4]),"+f"(c_3_0[5]),"+f"(c_3_0[6]),"+f"(c_3_0[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 1, 0;" : "+f"(c_3_1[0]),"+f"(c_3_1[1]),"+f"(c_3_1[2]),"+f"(c_3_1[3]),"+f"(c_3_1[4]),"+f"(c_3_1[5]),"+f"(c_3_1[6]),"+f"(c_3_1[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 6u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 134u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 262u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 390u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 6u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 134u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_2_0), "=r"(a1_2_1), "=r"(a1_2_2), "=r"(a1_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 262u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 2, 0;" : "+f"(c_3_2[0]),"+f"(c_3_2[1]),"+f"(c_3_2[2]),"+f"(c_3_2[3]),"+f"(c_3_2[4]),"+f"(c_3_2[5]),"+f"(c_3_2[6]),"+f"(c_3_2[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_3_0), "=r"(a1_3_1), "=r"(a1_3_2), "=r"(a1_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 390u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 3, 0;" : "+f"(c_3_3[0]),"+f"(c_3_3[1]),"+f"(c_3_3[2]),"+f"(c_3_3[3]),"+f"(c_3_3[4]),"+f"(c_3_3[5]),"+f"(c_3_3[6]),"+f"(c_3_3[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 384u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 384u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
                            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __ppu_barrier_sync(0, 512, 1);
        const bool is_cur_k = (kt + 3 < k_tiles);
        if (is_cur_k || overlap_next) {
          const int kt_arg = is_cur_k ? (kt + 3) : (kt + 3 - k_tiles);
          issue_stage(kt_arg, stg,
                      is_cur_k ? w_e : nxt_w_e,
                      is_cur_k ? wsf_e : nxt_wsf_e,
                      is_cur_k ? a_base : nxt_a_base,
                      is_cur_k ? asf_base : nxt_asf_base,
                      is_cur_k ? m_active : nxt_m_active,
                      is_cur_k ? n0 : nxt_n0,
                      is_cur_k ? pln_sa : nxt_pln_sa,
                      false,
                      is_cur_k ? need_wait2 : false,
                      is_cur_k ? global_mb : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (stg == 2) {
          stg = 0;
          sa_cur = sa_base_cur;
          sb_cur = sb_base_16b;
          ssfa_cur = ssfa_base_cur;
          ssfb_cur = ssfb_base_b;
        } else {
          ++stg;
          sa_cur += 2048u;
          sb_cur += 2048u;
          ssfa_cur += 2176u;
          ssfb_cur += 2176u;
        }
                            asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 0, 0;" : "+f"(c_3_0[0]),"+f"(c_3_0[1]),"+f"(c_3_0[2]),"+f"(c_3_0[3]),"+f"(c_3_0[4]),"+f"(c_3_0[5]),"+f"(c_3_0[6]),"+f"(c_3_0[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_0_0),"r"(b1_0_1),"r"(b1_0_2),"r"(b1_0_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 1, 0;" : "+f"(c_3_1[0]),"+f"(c_3_1[1]),"+f"(c_3_1[2]),"+f"(c_3_1[3]),"+f"(c_3_1[4]),"+f"(c_3_1[5]),"+f"(c_3_1[6]),"+f"(c_3_1[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_0_0), "=r"(b0_0_1), "=r"(b0_0_2), "=r"(b0_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 0u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_1_0), "=r"(b0_1_1), "=r"(b0_1_2), "=r"(b0_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 128u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_2_0), "=r"(b0_2_1), "=r"(b0_2_2), "=r"(b0_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 256u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_1_0),"r"(b1_1_1),"r"(b1_1_2),"r"(b1_1_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b0_3_0), "=r"(b0_3_1), "=r"(b0_3_2), "=r"(b0_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 384u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_0_0), "=r"(a0_0_1), "=r"(a0_0_2), "=r"(a0_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 0u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_1_0), "=r"(a0_1_1), "=r"(a0_1_2), "=r"(a0_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 128u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_2_0), "=r"(a0_2_1), "=r"(a0_2_2), "=r"(a0_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 256u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 2, 0;" : "+f"(c_3_2[0]),"+f"(c_3_2[1]),"+f"(c_3_2[2]),"+f"(c_3_2[3]),"+f"(c_3_2[4]),"+f"(c_3_2[5]),"+f"(c_3_2[6]),"+f"(c_3_2[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_2_0),"r"(b1_2_1),"r"(b1_2_2),"r"(b1_2_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a0_3_0), "=r"(a0_3_1), "=r"(a0_3_2), "=r"(a0_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 384u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 3, 0;" : "+f"(c_3_3[0]),"+f"(c_3_3[1]),"+f"(c_3_3[2]),"+f"(c_3_3[3]),"+f"(c_3_3[4]),"+f"(c_3_3[5]),"+f"(c_3_3[6]),"+f"(c_3_3[7]) : "r"(a1_3_0),"r"(a1_3_1),"r"(a1_3_2),"r"(a1_3_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_0) : "r"(ssfa_cur + 0u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a1_2_0),"r"(a1_2_1),"r"(a1_2_2),"r"(a1_2_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_0) : "r"(ssfb_cur + 0u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a1_1_0),"r"(a1_1_1),"r"(a1_1_2),"r"(a1_1_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a1_0_0),"r"(a1_0_1),"r"(a1_0_2),"r"(a1_0_3),"r"(b1_3_0),"r"(b1_3_1),"r"(b1_3_2),"r"(b1_3_3),"r"(rSFA_1),"r"(rSFB_1));
                    if (kt + 1 < k_tiles) {         asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 0, 0;" : "+f"(c_0_0[0]),"+f"(c_0_0[1]),"+f"(c_0_0[2]),"+f"(c_0_0[3]),"+f"(c_0_0[4]),"+f"(c_0_0[5]),"+f"(c_0_0[6]),"+f"(c_0_0[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 0, 0;" : "+f"(c_1_0[0]),"+f"(c_1_0[1]),"+f"(c_1_0[2]),"+f"(c_1_0[3]),"+f"(c_1_0[4]),"+f"(c_1_0[5]),"+f"(c_1_0[6]),"+f"(c_1_0[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 0, 0;" : "+f"(c_2_0[0]),"+f"(c_2_0[1]),"+f"(c_2_0[2]),"+f"(c_2_0[3]),"+f"(c_2_0[4]),"+f"(c_2_0[5]),"+f"(c_2_0[6]),"+f"(c_2_0[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 0, 0;" : "+f"(c_3_0[0]),"+f"(c_3_0[1]),"+f"(c_3_0[2]),"+f"(c_3_0[3]),"+f"(c_3_0[4]),"+f"(c_3_0[5]),"+f"(c_3_0[6]),"+f"(c_3_0[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_0_0),"r"(b0_0_1),"r"(b0_0_2),"r"(b0_0_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 1, 0;" : "+f"(c_3_1[0]),"+f"(c_3_1[1]),"+f"(c_3_1[2]),"+f"(c_3_1[3]),"+f"(c_3_1[4]),"+f"(c_3_1[5]),"+f"(c_3_1[6]),"+f"(c_3_1[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_0_0), "=r"(b1_0_1), "=r"(b1_0_2), "=r"(b1_0_3) : "l"(static_cast<unsigned long long>(sb_cur + 2u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 1, 0;" : "+f"(c_2_1[0]),"+f"(c_2_1[1]),"+f"(c_2_1[2]),"+f"(c_2_1[3]),"+f"(c_2_1[4]),"+f"(c_2_1[5]),"+f"(c_2_1[6]),"+f"(c_2_1[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_1_0), "=r"(b1_1_1), "=r"(b1_1_2), "=r"(b1_1_3) : "l"(static_cast<unsigned long long>(sb_cur + 130u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 1, 0;" : "+f"(c_1_1[0]),"+f"(c_1_1[1]),"+f"(c_1_1[2]),"+f"(c_1_1[3]),"+f"(c_1_1[4]),"+f"(c_1_1[5]),"+f"(c_1_1[6]),"+f"(c_1_1[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_2_0), "=r"(b1_2_1), "=r"(b1_2_2), "=r"(b1_2_3) : "l"(static_cast<unsigned long long>(sb_cur + 258u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 1, 0;" : "+f"(c_0_1[0]),"+f"(c_0_1[1]),"+f"(c_0_1[2]),"+f"(c_0_1[3]),"+f"(c_0_1[4]),"+f"(c_0_1[5]),"+f"(c_0_1[6]),"+f"(c_0_1[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_1_0),"r"(b0_1_1),"r"(b0_1_2),"r"(b0_1_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(b1_3_0), "=r"(b1_3_1), "=r"(b1_3_2), "=r"(b1_3_3) : "l"(static_cast<unsigned long long>(sb_cur + 386u)), "r"(64), "r"(1), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 2, 0;" : "+f"(c_0_2[0]),"+f"(c_0_2[1]),"+f"(c_0_2[2]),"+f"(c_0_2[3]),"+f"(c_0_2[4]),"+f"(c_0_2[5]),"+f"(c_0_2[6]),"+f"(c_0_2[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_0_0), "=r"(a1_0_1), "=r"(a1_0_2), "=r"(a1_0_3) : "l"(static_cast<unsigned long long>(sa_cur + 2u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 2, 0;" : "+f"(c_1_2[0]),"+f"(c_1_2[1]),"+f"(c_1_2[2]),"+f"(c_1_2[3]),"+f"(c_1_2[4]),"+f"(c_1_2[5]),"+f"(c_1_2[6]),"+f"(c_1_2[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_1_0), "=r"(a1_1_1), "=r"(a1_1_2), "=r"(a1_1_3) : "l"(static_cast<unsigned long long>(sa_cur + 130u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 2, 0;" : "+f"(c_2_2[0]),"+f"(c_2_2[1]),"+f"(c_2_2[2]),"+f"(c_2_2[3]),"+f"(c_2_2[4]),"+f"(c_2_2[5]),"+f"(c_2_2[6]),"+f"(c_2_2[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_2_0), "=r"(a1_2_1), "=r"(a1_2_2), "=r"(a1_2_3) : "l"(static_cast<unsigned long long>(sa_cur + 258u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 2, 0;" : "+f"(c_3_2[0]),"+f"(c_3_2[1]),"+f"(c_3_2[2]),"+f"(c_3_2[3]),"+f"(c_3_2[4]),"+f"(c_3_2[5]),"+f"(c_3_2[6]),"+f"(c_3_2[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_2_0),"r"(b0_2_1),"r"(b0_2_2),"r"(b0_2_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;" : "=r"(a1_3_0), "=r"(a1_3_1), "=r"(a1_3_2), "=r"(a1_3_3) : "l"(static_cast<unsigned long long>(sa_cur + 386u)), "r"(1), "r"(64), "n"(0) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 3, 3, 0;" : "+f"(c_3_3[0]),"+f"(c_3_3[1]),"+f"(c_3_3[2]),"+f"(c_3_3[3]),"+f"(c_3_3[4]),"+f"(c_3_3[5]),"+f"(c_3_3[6]),"+f"(c_3_3[7]) : "r"(a0_3_0),"r"(a0_3_1),"r"(a0_3_2),"r"(a0_3_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFA_1) : "r"(ssfa_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 2, 3, 0;" : "+f"(c_2_3[0]),"+f"(c_2_3[1]),"+f"(c_2_3[2]),"+f"(c_2_3[3]),"+f"(c_2_3[4]),"+f"(c_2_3[5]),"+f"(c_2_3[6]),"+f"(c_2_3[7]) : "r"(a0_2_0),"r"(a0_2_1),"r"(a0_2_2),"r"(a0_2_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(rSFB_1) : "r"(ssfb_cur + 128u) : "memory");
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 1, 3, 0;" : "+f"(c_1_3[0]),"+f"(c_1_3[1]),"+f"(c_1_3[2]),"+f"(c_1_3[3]),"+f"(c_1_3[4]),"+f"(c_1_3[5]),"+f"(c_1_3[6]),"+f"(c_1_3[7]) : "r"(a0_1_0),"r"(a0_1_1),"r"(a0_1_2),"r"(a0_1_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0));
        asm volatile("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17}, 0, 3, 0;" : "+f"(c_0_3[0]),"+f"(c_0_3[1]),"+f"(c_0_3[2]),"+f"(c_0_3[3]),"+f"(c_0_3[4]),"+f"(c_0_3[5]),"+f"(c_0_3[6]),"+f"(c_0_3[7]) : "r"(a0_0_0),"r"(a0_0_1),"r"(a0_0_2),"r"(a0_0_3),"r"(b0_3_0),"r"(b0_3_1),"r"(b0_3_2),"r"(b0_3_3),"r"(rSFA_0),"r"(rSFB_0)); }
                }
            }

      }
      if (!overlap_next) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __ppu_barrier_sync(0, 512, 1);
      }

        uint4* sEpi_base = reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(smem_ptr) + 209664);
        const unsigned int* mb_src = reinterpret_cast<const unsigned int*>(src_info_ptr) + static_cast<long long>(global_mb) * 256;
        const int odd = c4 & 1;
        const int hi = c4 >> 1;
        const int n_blks256 = hidden >> 8;
        const long long sc_p_off = off_scatter + static_cast<long long>(parity) * static_cast<long long>(raw_stride) * n_blks256 * topk * 512ll;
        unsigned long long scatter_dst = 0;
        if (scatter_item != 0xffffffffu) {
          const int token = scatter_item >> 11;
          const int rank = (scatter_item >> 5) & 63u;
          const int slot = scatter_item & 31u;
          const int physical = (token | scatter_mask) < raw_stride ? token ^ ((token >> 6) & scatter_mask) : token;
          const long long block = (static_cast<long long>(parity) * n_blks256 + n_block) * topk + slot;
          scatter_dst = get_peer_base(rank) + off_scatter + (block * raw_stride + physical) * 512ll;
        }
        if (tid == 0 && do_tail_steal && nxt_tid + grid >= tail) {
          unsigned int id = (nxt_tid < total_tasks) ? (tail + atomicAdd(ctrl + 2, 1u)) : total_tasks;
          sTicket[3] = id;
          if (id < total_tasks) reinterpret_cast<uint4*>(sTicket + 4)[0] = __ldcg(tasks + id);
        }
        if (0 < wm_eff) { // ms = 0
          uint4* sEpi = sEpi_base + 0;
          { const int s_row = wm * 16 + 0 + r4;
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_0_0[1]), "f"(c_0_0[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_0_0[5]), "f"(c_0_0[4]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_0_1[1]), "f"(c_0_1[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_0_1[5]), "f"(c_0_1[4]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 0) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 1) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 2) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 3) ^ ((s_row & 7) << 2))*4] = pB1;
            }
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_0_2[1]), "f"(c_0_2[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_0_2[5]), "f"(c_0_2[4]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_0_3[1]), "f"(c_0_3[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_0_3[5]), "f"(c_0_3[4]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 4) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 5) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 6) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 7) ^ ((s_row & 7) << 2))*4] = pB1;
            }
          }
          { const int s_row = wm * 16 + 8 + r4;
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_0_0[3]), "f"(c_0_0[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_0_0[7]), "f"(c_0_0[6]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_0_1[3]), "f"(c_0_1[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_0_1[7]), "f"(c_0_1[6]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 0) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 1) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 2) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 3) ^ ((s_row & 7) << 2))*4] = pB1;
            }
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_0_2[3]), "f"(c_0_2[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_0_2[7]), "f"(c_0_2[6]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_0_3[3]), "f"(c_0_3[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_0_3[7]), "f"(c_0_3[6]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 4) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 5) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 6) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 7) ^ ((s_row & 7) << 2))*4] = pB1;
            }
          }
          __ppu_barrier_sync(0, 512, 1);
      if (do_tail_steal && nxt_tid + grid >= tail) { unsigned int id = sTicket[3]; if (id < total_tasks) queued_task = reinterpret_cast<const uint4*>(sTicket + 4)[0]; }
          #pragma unroll
          for (int ri = 0; ri < 4; ++ri) {
            const unsigned int info = __shfl_sync(0xffffffffu, scatter_item, 0 * 4 + ri);
            if (info != 0xffffffffu) {
              const int r = (warp >> 2) * 16 + (warp & 3) * 4 + ri;
              const int dst_tok = static_cast<int>(info >> 11);
              const int dst_rank = static_cast<int>((info >> 5) & 63u);
              const int dst_slot = static_cast<int>(info & 31u);
              const uint4 val = sEpi[r * 32 + (lane ^ ((r & 7) << 2))];
              unsigned char* dst = reinterpret_cast<unsigned char*>(__shfl_sync(0xffffffffu, scatter_dst, 0 * 4 + ri)) + lane * 16;
              if (dst_rank == my_rank) {
                __ppu_global_stbl_bulk_b32x4(reinterpret_cast<uint4*>(dst), val);
              } else {
                __ppu_remote_store_bulk_volatile_b32x4(reinterpret_cast<volatile void*>(dst), val);
              }
            }
          }
          if (!is_quarter_m) __ppu_barrier_sync(0, 512, 1);
        }
        if (16 < wm_eff) { // ms = 1
          uint4* sEpi = sEpi_base + 0;
          { const int s_row = wm * 16 + 0 + r4;
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_1_0[1]), "f"(c_1_0[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_1_0[5]), "f"(c_1_0[4]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_1_1[1]), "f"(c_1_1[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_1_1[5]), "f"(c_1_1[4]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 0) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 1) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 2) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 3) ^ ((s_row & 7) << 2))*4] = pB1;
            }
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_1_2[1]), "f"(c_1_2[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_1_2[5]), "f"(c_1_2[4]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_1_3[1]), "f"(c_1_3[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_1_3[5]), "f"(c_1_3[4]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 4) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 5) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 6) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 7) ^ ((s_row & 7) << 2))*4] = pB1;
            }
          }
          { const int s_row = wm * 16 + 8 + r4;
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_1_0[3]), "f"(c_1_0[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_1_0[7]), "f"(c_1_0[6]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_1_1[3]), "f"(c_1_1[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_1_1[7]), "f"(c_1_1[6]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 0) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 1) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 2) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 3) ^ ((s_row & 7) << 2))*4] = pB1;
            }
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_1_2[3]), "f"(c_1_2[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_1_2[7]), "f"(c_1_2[6]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_1_3[3]), "f"(c_1_3[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_1_3[7]), "f"(c_1_3[6]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 4) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 5) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 6) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 7) ^ ((s_row & 7) << 2))*4] = pB1;
            }
          }
          __ppu_barrier_sync(0, 512, 1);
          #pragma unroll
          for (int ri = 0; ri < 4; ++ri) {
            const unsigned int info = __shfl_sync(0xffffffffu, scatter_item, 1 * 4 + ri);
            if (info != 0xffffffffu) {
              const int r = (warp >> 2) * 16 + (warp & 3) * 4 + ri;
              const int dst_tok = static_cast<int>(info >> 11);
              const int dst_rank = static_cast<int>((info >> 5) & 63u);
              const int dst_slot = static_cast<int>(info & 31u);
              const uint4 val = sEpi[r * 32 + (lane ^ ((r & 7) << 2))];
              unsigned char* dst = reinterpret_cast<unsigned char*>(__shfl_sync(0xffffffffu, scatter_dst, 1 * 4 + ri)) + lane * 16;
              if (dst_rank == my_rank) {
                __ppu_global_stbl_bulk_b32x4(reinterpret_cast<uint4*>(dst), val);
              } else {
                __ppu_remote_store_bulk_volatile_b32x4(reinterpret_cast<volatile void*>(dst), val);
              }
            }
          }
          if (!is_half_m) __ppu_barrier_sync(0, 512, 1);
        }
        if (32 < wm_eff) { // ms = 2
          uint4* sEpi = sEpi_base + 0;
          { const int s_row = wm * 16 + 0 + r4;
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_2_0[1]), "f"(c_2_0[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_2_0[5]), "f"(c_2_0[4]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_2_1[1]), "f"(c_2_1[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_2_1[5]), "f"(c_2_1[4]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 0) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 1) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 2) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 3) ^ ((s_row & 7) << 2))*4] = pB1;
            }
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_2_2[1]), "f"(c_2_2[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_2_2[5]), "f"(c_2_2[4]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_2_3[1]), "f"(c_2_3[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_2_3[5]), "f"(c_2_3[4]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 4) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 5) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 6) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 7) ^ ((s_row & 7) << 2))*4] = pB1;
            }
          }
          { const int s_row = wm * 16 + 8 + r4;
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_2_0[3]), "f"(c_2_0[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_2_0[7]), "f"(c_2_0[6]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_2_1[3]), "f"(c_2_1[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_2_1[7]), "f"(c_2_1[6]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 0) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 1) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 2) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 3) ^ ((s_row & 7) << 2))*4] = pB1;
            }
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_2_2[3]), "f"(c_2_2[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_2_2[7]), "f"(c_2_2[6]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_2_3[3]), "f"(c_2_3[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_2_3[7]), "f"(c_2_3[6]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 4) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 5) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 6) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 7) ^ ((s_row & 7) << 2))*4] = pB1;
            }
          }
          __ppu_barrier_sync(0, 512, 1);
          #pragma unroll
          for (int ri = 0; ri < 4; ++ri) {
            const unsigned int info = __shfl_sync(0xffffffffu, scatter_item, 2 * 4 + ri);
            if (info != 0xffffffffu) {
              const int r = (warp >> 2) * 16 + (warp & 3) * 4 + ri;
              const int dst_tok = static_cast<int>(info >> 11);
              const int dst_rank = static_cast<int>((info >> 5) & 63u);
              const int dst_slot = static_cast<int>(info & 31u);
              const uint4 val = sEpi[r * 32 + (lane ^ ((r & 7) << 2))];
              unsigned char* dst = reinterpret_cast<unsigned char*>(__shfl_sync(0xffffffffu, scatter_dst, 2 * 4 + ri)) + lane * 16;
              if (dst_rank == my_rank) {
                __ppu_global_stbl_bulk_b32x4(reinterpret_cast<uint4*>(dst), val);
              } else {
                __ppu_remote_store_bulk_volatile_b32x4(reinterpret_cast<volatile void*>(dst), val);
              }
            }
          }
          if (wm_eff == 64) __ppu_barrier_sync(0, 512, 1);
        }
        if (48 < wm_eff) { // ms = 3
          uint4* sEpi = sEpi_base + 0;
          { const int s_row = wm * 16 + 0 + r4;
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_3_0[1]), "f"(c_3_0[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_3_0[5]), "f"(c_3_0[4]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_3_1[1]), "f"(c_3_1[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_3_1[5]), "f"(c_3_1[4]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 0) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 1) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 2) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 3) ^ ((s_row & 7) << 2))*4] = pB1;
            }
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_3_2[1]), "f"(c_3_2[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_3_2[5]), "f"(c_3_2[4]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_3_3[1]), "f"(c_3_3[0]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_3_3[5]), "f"(c_3_3[4]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 4) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 5) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 6) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 7) ^ ((s_row & 7) << 2))*4] = pB1;
            }
          }
          { const int s_row = wm * 16 + 8 + r4;
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_3_0[3]), "f"(c_3_0[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_3_0[7]), "f"(c_3_0[6]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_3_1[3]), "f"(c_3_1[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_3_1[7]), "f"(c_3_1[6]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 0) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 1) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 2) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 3) ^ ((s_row & 7) << 2))*4] = pB1;
            }
            { unsigned int pA0, pA1, pB0, pB1;
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA0) : "f"(c_3_2[3]), "f"(c_3_2[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pA1) : "f"(c_3_2[7]), "f"(c_3_2[6]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB0) : "f"(c_3_3[3]), "f"(c_3_3[2]));
              asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(pB1) : "f"(c_3_3[7]), "f"(c_3_3[6]));
unsigned int* words = reinterpret_cast<unsigned int*>(sEpi) + s_row*128 + c4;
              words[((wn*8 + 4) ^ ((s_row & 7) << 2))*4] = pA0;
              words[((wn*8 + 5) ^ ((s_row & 7) << 2))*4] = pA1;
              words[((wn*8 + 6) ^ ((s_row & 7) << 2))*4] = pB0;
              words[((wn*8 + 7) ^ ((s_row & 7) << 2))*4] = pB1;
            }
          }
          __ppu_barrier_sync(0, 512, 1);
          #pragma unroll
          for (int ri = 0; ri < 4; ++ri) {
            const unsigned int info = __shfl_sync(0xffffffffu, scatter_item, 3 * 4 + ri);
            if (info != 0xffffffffu) {
              const int r = (warp >> 2) * 16 + (warp & 3) * 4 + ri;
              const int dst_tok = static_cast<int>(info >> 11);
              const int dst_rank = static_cast<int>((info >> 5) & 63u);
              const int dst_slot = static_cast<int>(info & 31u);
              const uint4 val = sEpi[r * 32 + (lane ^ ((r & 7) << 2))];
              unsigned char* dst = reinterpret_cast<unsigned char*>(__shfl_sync(0xffffffffu, scatter_dst, 3 * 4 + ri)) + lane * 16;
              if (dst_rank == my_rank) {
                __ppu_global_stbl_bulk_b32x4(reinterpret_cast<uint4*>(dst), val);
              } else {
                __ppu_remote_store_bulk_volatile_b32x4(reinterpret_cast<volatile void*>(dst), val);
              }
            }
          }
        }
    cur_tid = nxt_tid;
    nxt_tid = (do_tail_steal && nxt_tid + grid >= tail) ? sTicket[3] : nxt_tid + grid;
    pipe_hot = overlap_next;
  }

  __syncwarp();
  if (lane == 0) {
    __ppu_wait_remote_vstcnt(0);
    __ppu_threadfence_system_uncache();
  }
  if ((threadIdx.x & 31u) == 0u) {
    asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {
    unsigned int old_done;
    asm volatile("ppu.atom.add.release.gpu.global.u32 %0, [%1], %2;"
                 : "=r"(old_done) : "l"(ctrl + 10), "r"(1u) : "memory");
    sTicket[0] = (old_done + 1u == static_cast<unsigned int>(gridDim.x)) ? 1u : 0u;
  }
  __syncthreads();
  if (sTicket[0] != 0u) {
    if (tid == 0) {
      unsigned int done_obs;
      asm volatile("ppu.ld.acquire.gpu.global.b32 %0, [%1];"
                   : "=r"(done_obs) : "l"(ctrl + 10) : "memory");
      (void)done_obs;
      asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
    }
    __syncthreads();
    if (tid < ep_size) {
      unsigned int* arr = reinterpret_cast<unsigned int*>(ctrl_peers[tid] + 512);
      __stbl(arr + my_rank, gen);
    }
    __syncwarp();
    if (lane == 0 && tid < ep_size) __ppu_threadfence_system_uncache();
    if (tid == 0) {
      reinterpret_cast<unsigned long long*>(ctrl_own + 64)[5] = clock64();
    }
  }

}
#endif

#ifdef MEGA_MOE_STAGED_DEFINE_REDUCE
extern "C" __global__ __launch_bounds__(128, 1) void mega_moe_staged_reduce_kernel(
    const unsigned long long* peer_bases_ptr,
    const unsigned long long* ctrl_peer_bases_ptr,
    const long long* ids_ptr,
    const float* wts_ptr,
    __ppu_bfloat16* y_ptr,
    int num_tokens, int raw_stride, int my_rank, long long off_scatter) {
  constexpr int hidden = MEGA_MOE_STAGED_HIDDEN;
  constexpr int num_experts = MEGA_MOE_STAGED_NUM_EXPERTS;
  constexpr int topk = MEGA_MOE_STAGED_TOPK;
  constexpr int ep_size = MEGA_MOE_STAGED_EP_SIZE;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = __ppu_read_firstlane(tid >> 5);
  const int lane = tid & 31;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  const int g_warp = static_cast<int>(blockIdx.x) * num_warps + warp;
  const int total_warps = static_cast<int>(gridDim.x) * num_warps;

  // Only CTAs with a possible output stripe need to poll the scatter arrivals.
  // CTA 0 always waits, including on an empty rank, before this generation can retire.
  if (blockIdx.x != 0 && static_cast<long long>(blockIdx.x) * num_warps >=
      static_cast<long long>(num_tokens) * (hidden >> 8)) return;

  const unsigned long long* peer_bases = reinterpret_cast<const unsigned long long*>(peer_bases_ptr);
  const unsigned long long* ctrl_peers = reinterpret_cast<const unsigned long long*>(ctrl_peer_bases_ptr);
  const unsigned long long own_base = peer_bases[my_rank];
  const unsigned long long ctrl_own = ctrl_peers[my_rank];
  const unsigned int* ctrl = reinterpret_cast<const unsigned int*>(ctrl_own + 0);
  const unsigned int gen = __ldbl(ctrl + 7);
  const int scatter_mask = static_cast<int>(__ldbl(reinterpret_cast<const unsigned int*>(ctrl_own + 10088)));
  const unsigned int parity = gen & 1u;

  const unsigned int* sc_arr = reinterpret_cast<const unsigned int*>(ctrl_own + 512);
  if (tid < ep_size) {
    unsigned int obs;
    do {
      asm volatile("" ::: "memory");
      obs = __ldbl(sc_arr + tid);
    } while (obs != gen);
  }
  __syncthreads();

  if (num_tokens <= 0) {
    if (static_cast<int>(blockIdx.x) == 0 && tid == 0) reinterpret_cast<unsigned long long*>(ctrl_own + 64)[6] = clock64();
    return;
  }

  const int n_blks256 = hidden >> 8;  // 20 for H=5120
  const long long sc_p_off = off_scatter + static_cast<long long>(parity) * static_cast<long long>(raw_stride) * n_blks256 * topk * 512ll;
  const unsigned char* sc_base = reinterpret_cast<const unsigned char*>(own_base + sc_p_off);
  const long long* ids = reinterpret_cast<const long long*>(ids_ptr);
  const float* wts = reinterpret_cast<const float*>(wts_ptr);
  __ppu_bfloat16* y = reinterpret_cast<__ppu_bfloat16*>(y_ptr);
  auto ld_u4 = [](const unsigned char* addr) -> uint4 {
    return __ppu_global_ldbl_bulk_b32x4(addr);
  };

  int kSplits = 1;
  int chunk_nbs = n_blks256;
  if (num_tokens * n_blks256 <= total_warps) {
    kSplits = n_blks256;
    chunk_nbs = 1;
  } else if (n_blks256 == 20 && num_tokens <= 512) {
    if (num_tokens * 20 <= total_warps * 2) {
      kSplits = 20; chunk_nbs = 1;
    } else if (num_tokens * 4 >= total_warps && num_tokens * 4 <= total_warps * 2 + 128) {
      kSplits = 4; chunk_nbs = 5;
    } else if (num_tokens * 5 >= total_warps) {
      kSplits = 5; chunk_nbs = 4;
    } else {
      kSplits = 10; chunk_nbs = 2;
    }
  } else if (n_blks256 % 4 == 0) {
    int sp_shift = 2;
    if (num_tokens * 4 <= total_warps) sp_shift = 2;
    else if (num_tokens * 2 <= total_warps) sp_shift = 1;
    else if (num_tokens <= total_warps) sp_shift = 0;
    else sp_shift = 2;
    kSplits = 1 << sp_shift;
    chunk_nbs = n_blks256 >> sp_shift;
  }
  const int total_chunks = num_tokens * kSplits;
  const long long slot_byte_stride = static_cast<long long>(raw_stride) * 512ll;
  const long long nb_byte_stride = slot_byte_stride * topk;

  for (int ci = g_warp; ci < total_chunks; ci += total_warps) {
    // Adjacent warps gather neighboring token rows in each hidden-dimension slice.
    const bool adjacent = ((ep_size == 4 || ep_size == 8) && num_tokens >= 2048) ||
                          (kSplits > 1 && num_tokens <= 512);
    const int sp = adjacent ? ci / num_tokens : ci % kSplits;
    const int tok = adjacent ? ci - sp * num_tokens : ci / kSplits;
    const int nb_beg = sp * chunk_nbs;
    const int nb_end = (sp + 1 == kSplits) ? n_blks256 : (nb_beg + chunk_nbs);

    const long long* row_ids = ids + static_cast<long long>(tok) * topk;
    const float* row_wts = wts + static_cast<long long>(tok) * topk;
    unsigned int valid_bit = 0u;
    int my_e = -1;
    float my_w = 0.0f;
    if (lane < topk) {
      long long e = __ldg(row_ids + lane);
      if (e >= 0 && e < static_cast<long long>(num_experts)) {
        my_e = static_cast<int>(e);
        my_w = __ldg(row_wts + lane);
        valid_bit = 1u;
      }
    }
    const unsigned int valid_mask = __ballot_sync(0xffffffffu, valid_bit != 0u);
    int my_src_slot = lane;
    unsigned int has_dup_mask = 0u;
    if (valid_mask != 0u) {
      const unsigned int same_e = (valid_bit != 0u) ? __match_any_sync(valid_mask, my_e) : 0u;
      if (valid_bit != 0u) {
        my_src_slot = __ffs(static_cast<int>(same_e)) - 1;
      }
      has_dup_mask = __ballot_sync(0xffffffffu, valid_bit != 0u && my_src_slot != lane);
    }

    const unsigned char* p = sc_base + lane * 16 + ((static_cast<long long>(nb_beg) * topk + (0)) * raw_stride + ((tok | scatter_mask) < raw_stride ? (tok ^ ((tok >> 6) & scatter_mask)) : tok)) * 512ll;
    __ppu_bfloat16* dst_y = y + static_cast<long long>(tok) * hidden + nb_beg * 256 + lane * 8;

    if (topk == 6 && valid_mask == 0x3fu && has_dup_mask == 0u) {
      const float w0 = __shfl_sync(0xffffffffu, my_w, 0);
      const float w1 = __shfl_sync(0xffffffffu, my_w, 1);
      const float w2 = __shfl_sync(0xffffffffu, my_w, 2);
      const float w3 = __shfl_sync(0xffffffffu, my_w, 3);
      const float w4 = __shfl_sync(0xffffffffu, my_w, 4);
      const float w5 = __shfl_sync(0xffffffffu, my_w, 5);
      // 2-stage software-pipelined bulk loads: prefetch nb+1 while accumulating & storing nb!
      uint4 v0 = ld_u4(p + 0);
      uint4 v1 = ld_u4(p + slot_byte_stride);
      uint4 v2 = ld_u4(p + slot_byte_stride * 2);
      uint4 v3 = ld_u4(p + slot_byte_stride * 3);
      uint4 v4 = ld_u4(p + slot_byte_stride * 4);
      uint4 v5 = ld_u4(p + slot_byte_stride * 5);
      for (int nb = nb_beg; nb < nb_end; ++nb) {
        const unsigned char* pn = p + nb_byte_stride;
        uint4 n0, n1, n2, n3, n4, n5;
        if (nb + 1 < nb_end) {
          n0 = ld_u4(pn + 0);
          n1 = ld_u4(pn + slot_byte_stride);
          n2 = ld_u4(pn + slot_byte_stride * 2);
          n3 = ld_u4(pn + slot_byte_stride * 3);
          n4 = ld_u4(pn + slot_byte_stride * 4);
          n5 = ld_u4(pn + slot_byte_stride * 5);
        }
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

        auto acc_v = [&](const uint4& v, float w) {
          const __ppu_bfloat162* p2 = reinterpret_cast<const __ppu_bfloat162*>(&v);
          float2 f0 = DG_BF1622FLOAT2(p2[0]); a0 += f0.x * w; a1 += f0.y * w;
          float2 f1 = DG_BF1622FLOAT2(p2[1]); a2 += f1.x * w; a3 += f1.y * w;
          float2 f2 = DG_BF1622FLOAT2(p2[2]); a4 += f2.x * w; a5 += f2.y * w;
          float2 f3 = DG_BF1622FLOAT2(p2[3]); a6 += f3.x * w; a7 += f3.y * w;
        };
        acc_v(v0, w0); acc_v(v1, w1); acc_v(v2, w2); acc_v(v3, w3); acc_v(v4, w4); acc_v(v5, w5);
        uint4 out_v;
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.x) : "f"(a1), "f"(a0));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.y) : "f"(a3), "f"(a2));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.z) : "f"(a5), "f"(a4));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.w) : "f"(a7), "f"(a6));
        asm volatile("ppu.st.global.bl.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(dst_y), "r"(out_v.x), "r"(out_v.y), "r"(out_v.z), "r"(out_v.w) : "memory");
        p = pn;
        dst_y += 256;
        if (nb + 1 < nb_end) { v0 = n0; v1 = n1; v2 = n2; v3 = n3; v4 = n4; v5 = n5; }
      }
    } else {
      for (int nb = nb_beg; nb < nb_end; ++nb) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

        unsigned int m = valid_mask;
        while (m != 0u) {
          const int s = __ffs(static_cast<int>(m)) - 1;
          m &= (m - 1u);
          const float w = __shfl_sync(0xffffffffu, my_w, s);
          const int src_s = __shfl_sync(0xffffffffu, my_src_slot, s);
          const uint4 v = ld_u4(p + static_cast<long long>(src_s) * slot_byte_stride);
          const __ppu_bfloat162* p2 = reinterpret_cast<const __ppu_bfloat162*>(&v);
          float2 f0 = DG_BF1622FLOAT2(p2[0]); a0 += f0.x * w; a1 += f0.y * w;
          float2 f1 = DG_BF1622FLOAT2(p2[1]); a2 += f1.x * w; a3 += f1.y * w;
          float2 f2 = DG_BF1622FLOAT2(p2[2]); a4 += f2.x * w; a5 += f2.y * w;
          float2 f3 = DG_BF1622FLOAT2(p2[3]); a6 += f3.x * w; a7 += f3.y * w;
        }
        uint4 out_v;
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.x) : "f"(a1), "f"(a0));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.y) : "f"(a3), "f"(a2));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.z) : "f"(a5), "f"(a4));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.w) : "f"(a7), "f"(a6));
        asm volatile("ppu.st.global.bl.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(dst_y), "r"(out_v.x), "r"(out_v.y), "r"(out_v.z), "r"(out_v.w) : "memory");
        p += nb_byte_stride;
        dst_y += 256;
      }
    }
  }
  __syncthreads();
  if (static_cast<int>(blockIdx.x) == 0 && tid == 0) {
    reinterpret_cast<unsigned long long*>(ctrl_own + 64)[6] = clock64();
  }

}
#endif

#ifdef MEGA_MOE_STAGED_DEFINE_REDUCE_SHARED
extern "C" __global__ __launch_bounds__(128, 1) void mega_moe_staged_reduce_shared_kernel(
    const unsigned long long* peer_bases_ptr,
    const unsigned long long* ctrl_peer_bases_ptr,
    const long long* ids_ptr,
    const float* wts_ptr,
    __ppu_bfloat16* y_ptr,
    const __ppu_bfloat16* shared_ptr,
    int num_tokens, int raw_stride, int my_rank, long long off_scatter) {
  constexpr int hidden = MEGA_MOE_STAGED_HIDDEN;
  constexpr int num_experts = MEGA_MOE_STAGED_NUM_EXPERTS;
  constexpr int topk = MEGA_MOE_STAGED_TOPK;
  constexpr int ep_size = MEGA_MOE_STAGED_EP_SIZE;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = __ppu_read_firstlane(tid >> 5);
  const int lane = tid & 31;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  const int g_warp = static_cast<int>(blockIdx.x) * num_warps + warp;
  const int total_warps = static_cast<int>(gridDim.x) * num_warps;

  // Only CTAs with a possible output stripe need to poll the scatter arrivals.
  // CTA 0 always waits, including on an empty rank, before this generation can retire.
  if (blockIdx.x != 0 && static_cast<long long>(blockIdx.x) * num_warps >=
      static_cast<long long>(num_tokens) * (hidden >> 8)) return;

  const unsigned long long* peer_bases = reinterpret_cast<const unsigned long long*>(peer_bases_ptr);
  const unsigned long long* ctrl_peers = reinterpret_cast<const unsigned long long*>(ctrl_peer_bases_ptr);
  const unsigned long long own_base = peer_bases[my_rank];
  const unsigned long long ctrl_own = ctrl_peers[my_rank];
  const unsigned int* ctrl = reinterpret_cast<const unsigned int*>(ctrl_own + 0);
  const unsigned int gen = __ldbl(ctrl + 7);
  const int scatter_mask = static_cast<int>(__ldbl(reinterpret_cast<const unsigned int*>(ctrl_own + 10088)));
  const unsigned int parity = gen & 1u;

  const unsigned int* sc_arr = reinterpret_cast<const unsigned int*>(ctrl_own + 512);
  if (tid < ep_size) {
    unsigned int obs;
    do {
      asm volatile("" ::: "memory");
      obs = __ldbl(sc_arr + tid);
    } while (obs != gen);
  }
  __syncthreads();

  if (num_tokens <= 0) {
    if (static_cast<int>(blockIdx.x) == 0 && tid == 0) reinterpret_cast<unsigned long long*>(ctrl_own + 64)[6] = clock64();
    return;
  }

  const int n_blks256 = hidden >> 8;  // 20 for H=5120
  const long long sc_p_off = off_scatter + static_cast<long long>(parity) * static_cast<long long>(raw_stride) * n_blks256 * topk * 512ll;
  const unsigned char* sc_base = reinterpret_cast<const unsigned char*>(own_base + sc_p_off);
  const long long* ids = reinterpret_cast<const long long*>(ids_ptr);
  const float* wts = reinterpret_cast<const float*>(wts_ptr);
  __ppu_bfloat16* y = reinterpret_cast<__ppu_bfloat16*>(y_ptr);
  auto ld_u4 = [](const unsigned char* addr) -> uint4 {
    return __ppu_global_ldbl_bulk_b32x4(addr);
  };

  int kSplits = 1;
  int chunk_nbs = n_blks256;
  if (num_tokens * n_blks256 <= total_warps) {
    kSplits = n_blks256;
    chunk_nbs = 1;
  } else if (n_blks256 == 20 && num_tokens <= 512) {
    if (num_tokens * 20 <= total_warps * 2) {
      kSplits = 20; chunk_nbs = 1;
    } else if (num_tokens * 4 >= total_warps && num_tokens * 4 <= total_warps * 2 + 128) {
      kSplits = 4; chunk_nbs = 5;
    } else if (num_tokens * 5 >= total_warps) {
      kSplits = 5; chunk_nbs = 4;
    } else {
      kSplits = 10; chunk_nbs = 2;
    }
  } else if (n_blks256 % 4 == 0) {
    int sp_shift = 2;
    if (num_tokens * 4 <= total_warps) sp_shift = 2;
    else if (num_tokens * 2 <= total_warps) sp_shift = 1;
    else if (num_tokens <= total_warps) sp_shift = 0;
    else sp_shift = 2;
    kSplits = 1 << sp_shift;
    chunk_nbs = n_blks256 >> sp_shift;
  }
  const int total_chunks = num_tokens * kSplits;
  const long long slot_byte_stride = static_cast<long long>(raw_stride) * 512ll;
  const long long nb_byte_stride = slot_byte_stride * topk;

  for (int ci = g_warp; ci < total_chunks; ci += total_warps) {
    // Adjacent warps gather neighboring token rows in each hidden-dimension slice.
    const bool adjacent = ((ep_size == 4 || ep_size == 8) && num_tokens >= 2048) ||
                          (kSplits > 1 && num_tokens <= 512);
    const int sp = adjacent ? ci / num_tokens : ci % kSplits;
    const int tok = adjacent ? ci - sp * num_tokens : ci / kSplits;
    const int nb_beg = sp * chunk_nbs;
    const int nb_end = (sp + 1 == kSplits) ? n_blks256 : (nb_beg + chunk_nbs);

    const long long* row_ids = ids + static_cast<long long>(tok) * topk;
    const float* row_wts = wts + static_cast<long long>(tok) * topk;
    unsigned int valid_bit = 0u;
    int my_e = -1;
    float my_w = 0.0f;
    if (lane < topk) {
      long long e = __ldg(row_ids + lane);
      if (e >= 0 && e < static_cast<long long>(num_experts)) {
        my_e = static_cast<int>(e);
        my_w = __ldg(row_wts + lane);
        valid_bit = 1u;
      }
    }
    const unsigned int valid_mask = __ballot_sync(0xffffffffu, valid_bit != 0u);
    int my_src_slot = lane;
    unsigned int has_dup_mask = 0u;
    if (valid_mask != 0u) {
      const unsigned int same_e = (valid_bit != 0u) ? __match_any_sync(valid_mask, my_e) : 0u;
      if (valid_bit != 0u) {
        my_src_slot = __ffs(static_cast<int>(same_e)) - 1;
      }
      has_dup_mask = __ballot_sync(0xffffffffu, valid_bit != 0u && my_src_slot != lane);
    }

    const unsigned char* p = sc_base + lane * 16 + ((static_cast<long long>(nb_beg) * topk + (0)) * raw_stride + ((tok | scatter_mask) < raw_stride ? (tok ^ ((tok >> 6) & scatter_mask)) : tok)) * 512ll;
    __ppu_bfloat16* dst_y = y + static_cast<long long>(tok) * hidden + nb_beg * 256 + lane * 8;

    if (topk == 6 && valid_mask == 0x3fu && has_dup_mask == 0u) {
      const float w0 = __shfl_sync(0xffffffffu, my_w, 0);
      const float w1 = __shfl_sync(0xffffffffu, my_w, 1);
      const float w2 = __shfl_sync(0xffffffffu, my_w, 2);
      const float w3 = __shfl_sync(0xffffffffu, my_w, 3);
      const float w4 = __shfl_sync(0xffffffffu, my_w, 4);
      const float w5 = __shfl_sync(0xffffffffu, my_w, 5);
      // 2-stage software-pipelined bulk loads: prefetch nb+1 while accumulating & storing nb!
      uint4 v0 = ld_u4(p + 0);
      uint4 v1 = ld_u4(p + slot_byte_stride);
      uint4 v2 = ld_u4(p + slot_byte_stride * 2);
      uint4 v3 = ld_u4(p + slot_byte_stride * 3);
      uint4 v4 = ld_u4(p + slot_byte_stride * 4);
      uint4 v5 = ld_u4(p + slot_byte_stride * 5);
      for (int nb = nb_beg; nb < nb_end; ++nb) {
        const unsigned char* pn = p + nb_byte_stride;
        uint4 n0, n1, n2, n3, n4, n5;
        if (nb + 1 < nb_end) {
          n0 = ld_u4(pn + 0);
          n1 = ld_u4(pn + slot_byte_stride);
          n2 = ld_u4(pn + slot_byte_stride * 2);
          n3 = ld_u4(pn + slot_byte_stride * 3);
          n4 = ld_u4(pn + slot_byte_stride * 4);
          n5 = ld_u4(pn + slot_byte_stride * 5);
        }
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

        auto acc_v = [&](const uint4& v, float w) {
          const __ppu_bfloat162* p2 = reinterpret_cast<const __ppu_bfloat162*>(&v);
          float2 f0 = DG_BF1622FLOAT2(p2[0]); a0 += f0.x * w; a1 += f0.y * w;
          float2 f1 = DG_BF1622FLOAT2(p2[1]); a2 += f1.x * w; a3 += f1.y * w;
          float2 f2 = DG_BF1622FLOAT2(p2[2]); a4 += f2.x * w; a5 += f2.y * w;
          float2 f3 = DG_BF1622FLOAT2(p2[3]); a6 += f3.x * w; a7 += f3.y * w;
        };
        acc_v(v0, w0); acc_v(v1, w1); acc_v(v2, w2); acc_v(v3, w3); acc_v(v4, w4); acc_v(v5, w5);
        uint4 out_v;
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.x) : "f"(a1), "f"(a0));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.y) : "f"(a3), "f"(a2));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.z) : "f"(a5), "f"(a4));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.w) : "f"(a7), "f"(a6));
        {
          const __ppu_bfloat16* shared_row = reinterpret_cast<const __ppu_bfloat16*>(shared_ptr) + (dst_y - y);
          const uint4 sv = __ldbl(reinterpret_cast<const uint4*>(shared_row));
          unsigned int rout[4] = {out_v.x, out_v.y, out_v.z, out_v.w};
          const unsigned int shv[4] = {sv.x, sv.y, sv.z, sv.w};
          #pragma unroll
          for (int fi = 0; fi < 4; ++fi) {
            const __ppu_bfloat162 r2 = *reinterpret_cast<const __ppu_bfloat162*>(&rout[fi]);
            const __ppu_bfloat162 s2 = *reinterpret_cast<const __ppu_bfloat162*>(&shv[fi]);
            const float2 rf = DG_BF1622FLOAT2(r2);
            const float2 sf = DG_BF1622FLOAT2(s2);
            unsigned int res;
            asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(res) : "f"(rf.y + sf.y), "f"(rf.x + sf.x));
            rout[fi] = res;
          }
          out_v = make_uint4(rout[0], rout[1], rout[2], rout[3]);
        }
        asm volatile("ppu.st.global.bl.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(dst_y), "r"(out_v.x), "r"(out_v.y), "r"(out_v.z), "r"(out_v.w) : "memory");
        p = pn;
        dst_y += 256;
        if (nb + 1 < nb_end) { v0 = n0; v1 = n1; v2 = n2; v3 = n3; v4 = n4; v5 = n5; }
      }
    } else {
      for (int nb = nb_beg; nb < nb_end; ++nb) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

        unsigned int m = valid_mask;
        while (m != 0u) {
          const int s = __ffs(static_cast<int>(m)) - 1;
          m &= (m - 1u);
          const float w = __shfl_sync(0xffffffffu, my_w, s);
          const int src_s = __shfl_sync(0xffffffffu, my_src_slot, s);
          const uint4 v = ld_u4(p + static_cast<long long>(src_s) * slot_byte_stride);
          const __ppu_bfloat162* p2 = reinterpret_cast<const __ppu_bfloat162*>(&v);
          float2 f0 = DG_BF1622FLOAT2(p2[0]); a0 += f0.x * w; a1 += f0.y * w;
          float2 f1 = DG_BF1622FLOAT2(p2[1]); a2 += f1.x * w; a3 += f1.y * w;
          float2 f2 = DG_BF1622FLOAT2(p2[2]); a4 += f2.x * w; a5 += f2.y * w;
          float2 f3 = DG_BF1622FLOAT2(p2[3]); a6 += f3.x * w; a7 += f3.y * w;
        }
        uint4 out_v;
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.x) : "f"(a1), "f"(a0));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.y) : "f"(a3), "f"(a2));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.z) : "f"(a5), "f"(a4));
        asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(out_v.w) : "f"(a7), "f"(a6));
        {
          const __ppu_bfloat16* shared_row = reinterpret_cast<const __ppu_bfloat16*>(shared_ptr) + (dst_y - y);
          const uint4 sv = __ldbl(reinterpret_cast<const uint4*>(shared_row));
          unsigned int rout[4] = {out_v.x, out_v.y, out_v.z, out_v.w};
          const unsigned int shv[4] = {sv.x, sv.y, sv.z, sv.w};
          #pragma unroll
          for (int fi = 0; fi < 4; ++fi) {
            const __ppu_bfloat162 r2 = *reinterpret_cast<const __ppu_bfloat162*>(&rout[fi]);
            const __ppu_bfloat162 s2 = *reinterpret_cast<const __ppu_bfloat162*>(&shv[fi]);
            const float2 rf = DG_BF1622FLOAT2(r2);
            const float2 sf = DG_BF1622FLOAT2(s2);
            unsigned int res;
            asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;" : "=r"(res) : "f"(rf.y + sf.y), "f"(rf.x + sf.x));
            rout[fi] = res;
          }
          out_v = make_uint4(rout[0], rout[1], rout[2], rout[3]);
        }
        asm volatile("ppu.st.global.bl.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(dst_y), "r"(out_v.x), "r"(out_v.y), "r"(out_v.z), "r"(out_v.w) : "memory");
        p += nb_byte_stride;
        dst_y += 256;
      }
    }
  }
  __syncthreads();
  if (static_cast<int>(blockIdx.x) == 0 && tid == 0) {
    reinterpret_cast<unsigned long long*>(ctrl_own + 64)[6] = clock64();
  }

}
#endif
