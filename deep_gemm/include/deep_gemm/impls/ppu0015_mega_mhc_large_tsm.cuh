#pragma once

// CuTe-free persistent / single-wave Large-TSM shifted Mega-mHC kernel for PPU1.5.
// Shares Args and low-level primitives via ppu0015_mega_mhc_common.cuh without
// pulling in CuTe/CUTLASS or PPU1.0 headers during JIT compilation.

#include <deep_gemm/impls/ppu0015_mega_mhc_common.cuh>

namespace deep_gemm::mhc {

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
__device__ __forceinline__ void stage2_1ki_asm(
    float (&sq_mat)[8], float (&acc)[8], float (&acc_tail)[8],
    uint32_t a_addr, uint32_t bh_addr, uint32_t bl_addr, uint32_t bt_addr)
{
    uint32_t a0, a1, a2, a3, b0, b1, b2, b3, l0, l1, l2, l3, t0, t1, t2, t3;
    asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr) : "memory");
    asm volatile("ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%8,%9}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(sq_mat[0]), "+f"(sq_mat[1]), "+f"(sq_mat[2]), "+f"(sq_mat[3]), "+f"(sq_mat[4]), "+f"(sq_mat[5]), "+f"(sq_mat[6]), "+f"(sq_mat[7])
        : "r"(a0), "r"(a1) : "memory");
    asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(bh_addr) : "memory");
    asm volatile("ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%8,%9}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(sq_mat[0]), "+f"(sq_mat[1]), "+f"(sq_mat[2]), "+f"(sq_mat[3]), "+f"(sq_mat[4]), "+f"(sq_mat[5]), "+f"(sq_mat[6]), "+f"(sq_mat[7])
        : "r"(a2), "r"(a3) : "memory");
    asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(l0), "=r"(l1), "=r"(l2), "=r"(l3) : "r"(bl_addr) : "memory");
    asm volatile("ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3) : "memory");
    asm volatile("ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3) : "r"(bt_addr) : "memory");
    asm volatile(
        "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, {%20,%21,%22,%23}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 {%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, {%24,%25,%26,%27}, {%8,%9,%10,%11,%12,%13,%14,%15};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
          "+f"(acc_tail[0]), "+f"(acc_tail[1]), "+f"(acc_tail[2]), "+f"(acc_tail[3]), "+f"(acc_tail[4]), "+f"(acc_tail[5]), "+f"(acc_tail[6]), "+f"(acc_tail[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(l0), "r"(l1), "r"(l2), "r"(l3), "r"(t0), "r"(t1), "r"(t2), "r"(t3) : "memory");
}

#endif

template<int H, int S, int Iters, bool TailRows,
         bool StoreBF16, bool StoreFP8, bool PerTokenFP8, bool StoreFP4,
         int SchedMode = 0, bool Fp32Res = false, bool FuseFn = false,
         int NumSMs = 39, bool DieIsolated = true>
__device__ __forceinline__ void ppu0015_mega_mhc_large_tsm_device(Args a) {
    static_assert(H == 5120 && Iters == 20 && (S == 2 || S == 4 || S == 8 || S == 16) && NumSMs >= 16 && NumSMs <= 40,
                  "ppu0015_mega_mhc_large_tsm_device expects H=5120, Iters=20, S in {2,4,8,16}, 16<=NumSMs<=40");
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    using namespace primitives::tc02;
    constexpr int M = 32;
    constexpr int K = 64;
    constexpr int KBlocks = H / K;         // 80
    constexpr int KPerSplit = KBlocks / S; // 40 (S=2), 20 (S=4), 10 (S=8)
    constexpr int ASwizzle = 0;            // 128B swizzle for K=64
    constexpr int P26 = 26;
    constexpr bool IsOneWave = (SchedMode == 2);

    struct __align__(1024) Phase1Smem {
        __ppu_bfloat16 inputs[2][4][M * K];     // 32,768 B (100% double-buffered inputs!)
        __ppu_bfloat16 x_scratch[2][M * K];     //  8,192 B (double-buffered x, or x + shared tiles)
        __ppu_bfloat16 weights[4][2 * 24 * K];  // 24,576 B (all 4 routes!)
    }; // 65,536 B EXACT

    struct __align__(1024) Phase2Smem {
        uint4 extra[15][256];                   // 61,440 B (RegVectors=5, 256T)
        uint8_t sf[8][H / 32];                  //  1,280 B (8 warps x 160)
        uint32_t amax[4][2];                    //     32 B (S=8 2-warp/token amax exchange)
    }; // 62,752 B <= 65,536 B

    union __align__(1024) UnionSmem {
        Phase1Smem p1;
        Phase2Smem p2;
    };
    static_assert(sizeof(UnionSmem) == 65536, "UnionSmem must be 64 KiB");
    __shared__ __align__(1024) UnionSmem smem;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tokens = a.tokens;
    const int num_mb = (tokens + M - 1) / M;
    constexpr int StaticNumGroups = (SchedMode == 0) ? (DieIsolated ? 76 : 2 * NumSMs) : (SchedMode == 1) ? NumSMs : 0;
    const int num_groups = (StaticNumGroups > 0) ? StaticNumGroups : num_mb;
    int group_id = 0;
    int split = 0;
    int begin = 0;
    int end = KPerSplit;
    if constexpr (SchedMode == 1) {
        // NumSMs-group S=4 = 4*NumSMs CTAs: L2-coalesced same-split-per-SM (0% SM imbalance).
        const int cta_id = int(blockIdx.x);
        const int linear_by_cu = (cta_id % NumSMs) * 4 + (cta_id / NumSMs);
        split = linear_by_cu / NumSMs;
        group_id = linear_by_cu % NumSMs;
        begin = split * KPerSplit;
        end = begin + KPerSplit;
    } else if constexpr (SchedMode == 2) {
        // Single-wave L2-coalesced bitwise-invariant weighted Split-K (WSK) for num_mb*S <= 4*NumSMs:
        // Heavy SMs (cu < r, q+1 CTAs/SM) receive fewer K-blocks and light SMs (cu >= r, q CTAs/SM) more,
        // with identical [begin, end) boundaries across all groups for 100% bitwise token-invariance.
        const int cta_id = int(blockIdx.x);
        const int total_ctas = num_groups * S;
        const int q = total_ctas / NumSMs;
        const int r = total_ctas - q * NumSMs;
        const int cu = cta_id % NumSMs;
        const int slot = cta_id / NumSMs;
        const int n_heavy = r * (q + 1);
        const int idx = (cu < r)
            ? (cu * (q + 1) + slot)
            : (n_heavy + (cu - r) * q + slot);
        int rem_idx = idx;
        int sp_i = 0;
        #pragma unroll 1
        while (rem_idx >= num_groups) { rem_idx -= num_groups; ++sp_i; }
        group_id = rem_idx;
        split = sp_i;
        if (r == 0 || q == 0 || n_heavy > (S - 1) * num_groups) {
            begin = split * KPerSplit;
            end = begin + KPerSplit;
        } else {
            const int h_fixed = min((n_heavy + num_groups - 1) / num_groups, S - 1);
            const int l_fixed = S - h_fixed;
            const int denom = h_fixed * q + l_fixed * (q + 1);
            auto k_end = [&](int sp) -> int {
                if (sp <= 0) return 0;
                if (sp >= S) return KBlocks;
                const int nh = min(sp, h_fixed);
                const int nl = max(0, sp - h_fixed);
                return ((nh * q + nl * (q + 1)) * KBlocks + denom / 2) / denom;
            };
            begin = k_end(split);
            end   = k_end(split + 1);
        }
    } else if constexpr (!DieIsolated) {
        // Generic 2*NumSMs-group S=2 = 4*NumSMs CTAs: L2-coalesced same-split-per-SM for any CU count.
        const int cta_id = int(blockIdx.x);
        const int linear_by_cu = (cta_id % NumSMs) * 4 + (cta_id / NumSMs);
        split = linear_by_cu / StaticNumGroups;
        group_id = linear_by_cu % StaticNumGroups;
        begin = split * KPerSplit;
        end = begin + KPerSplit;
    } else {
        // Harvested 39-SM dual-die (20+19) die-isolated 76-group S=2 mapping.
        // Synchronize all 4*NumSMs CTAs before any surplus CTA exits so no SM slot
        // can be reused mid-assignment across repeated launches or graph replays.
        unsigned int cuid_u = 0;
        asm volatile("ppu.mov.u32 %0, %%cuid;" : "=r"(cuid_u));
        const int cuid = int(cuid_u);
        const int die = (cuid >= 20) ? 1 : 0;
        const int local_cu = cuid - die * 20;
        int* sm_info = reinterpret_cast<int*>(&smem);
        if (tid == 0) {
            const int slot = atomicAdd(a.counters + 160 + cuid, 1) & 3;
            unsigned int* dmask = reinterpret_cast<unsigned int*>(a.counters + 200);
            if (slot == 0) atomicOr(dmask + die, 1u << local_cu);
            __threadfence();
            constexpr unsigned long long kTotalCtas = static_cast<unsigned long long>(NumSMs * 4);
            auto* arrive_ptr = reinterpret_cast<unsigned long long*>(a.counters) + 101;
            const unsigned long long prev_a = atomicAdd(arrive_ptr, 1ULL);
            const unsigned long long tgt_a = (prev_a / kTotalCtas + 1ULL) * kTotalCtas;
            const volatile unsigned long long* va =
                reinterpret_cast<const volatile unsigned long long*>(arrive_ptr);
            #pragma unroll 1
            while (*va < tgt_a) { __nanosleep(4); }
            volatile unsigned int* vd = reinterpret_cast<volatile unsigned int*>(dmask);
            unsigned int m0 = vd[0], m1 = vd[1];
            #pragma unroll 1
            while (__popc(m0) + __popc(m1) < NumSMs) {
                __nanosleep(4);
                m0 = vd[0]; m1 = vd[1];
            }
            const unsigned int my_m = (die == 0) ? m0 : m1;
            const int cnt_my = __popc(my_m);
            int gid = -1;
            if (cnt_my == 20) {
                if (local_cu < 16) {
                    gid = local_cu * 4 + slot;
                } else if (slot < 3) {
                    gid = 64 + (local_cu - 16) * 3 + slot;
                }
            } else {
                // 19-SM die: find harvested CE (3 SMs), place 4 full CEs in 0..63 and 3-SM CE in 64..75
                const int my_ce = local_cu >> 2;
                int full_before = 0;
                int my_ce_cnt = __popc((my_m >> (my_ce * 4)) & 0xfu);
                if (my_ce_cnt == 4) {
                    for (int ce = 0; ce < my_ce; ++ce) {
                        if (__popc((my_m >> (ce * 4)) & 0xfu) == 4) ++full_before;
                    }
                    gid = (full_before * 4 + (local_cu & 3)) * 4 + slot;
                } else {
                    const unsigned int ce_bits = (my_m >> (my_ce * 4)) & 0xfu;
                    const int pos_in_ce = __popc(ce_bits & ((1u << (local_cu & 3)) - 1u));
                    gid = 64 + pos_in_ce * 4 + slot;
                }
            }
            sm_info[0] = gid;
        }
        __syncthreads();
        group_id = sm_info[0];
        __syncthreads();
        if (group_id < 0) return;
        split = die;
        begin = split * KPerSplit;
        end = begin + KPerSplit;
    }

    if constexpr (FuseFn) {
        // Single-kernel fused division-free per-split fn -> fn_bf16 (hi+lo) + split-0 weight -> weight_scaled (LaneContig).
        // Transitive happens-before: split-0 per-split barrier -> split-0 Phase 1 -> group Phase 1->2 barrier -> Phase 2.
        const int ng_f = (StaticNumGroups > 0) ? StaticNumGroups : num_groups;
        const int k_cnt = (SchedMode == 1) ? KPerSplit : (end - begin);
        const int total_chunks = k_cnt * 96;
        const int g_tid = group_id * 256 + tid;
        const int g_stride = ng_f * 256;
        const int c_off = g_tid & 7;
        const int c_start = g_tid >> 3;
        const int c_stride = ng_f * 32;
        constexpr int RowVec8 = H / 2;
        constexpr int ChVec8 = H / 8;
        const float max_finite_bf16 = __uint_as_float(0x7f7f0000u);
        for (int chunk = c_start; chunk < total_chunks; chunk += c_stride) {
            const int kb_off = chunk / 96;
            const int rc = chunk - kb_off * 96;
            const int row = rc >> 2;
            const int ch = rc & 3;
            const int col8 = ch * ChVec8 + (begin + kb_off) * 8 + c_off;
            const float* src = a.fn + (row * RowVec8 + col8) * 8;
            const float4 fv0 = __ldbl(reinterpret_cast<const float4*>(src));
            const float4 fv1 = __ldbl(reinterpret_cast<const float4*>(src + 4));
            uint4 hi4, lo4;
            auto* ph = reinterpret_cast<__ppu_bfloat162*>(&hi4);
            auto* pl = reinterpret_cast<__ppu_bfloat162*>(&lo4);
            auto conv4 = [&](float4 fv, int k) {
                const float cx = fminf(fmaxf(fv.x, -max_finite_bf16), max_finite_bf16);
                const float cy = fminf(fmaxf(fv.y, -max_finite_bf16), max_finite_bf16);
                const float cz = fminf(fmaxf(fv.z, -max_finite_bf16), max_finite_bf16);
                const float cw = fminf(fmaxf(fv.w, -max_finite_bf16), max_finite_bf16);
                ph[k]     = DG_FLOATS2BF162_RN(cx, cy);
                ph[k + 1] = DG_FLOATS2BF162_RN(cz, cw);
                const float2 fh0 = DG_BF1622FLOAT2(ph[k]);
                const float2 fh1 = DG_BF1622FLOAT2(ph[k + 1]);
                pl[k]     = DG_FLOATS2BF162_RN(fv.x - fh0.x, fv.y - fh0.y);
                pl[k + 1] = DG_FLOATS2BF162_RN(fv.z - fh1.x, fv.w - fh1.y);
            };
            conv4(fv0, 0);
            conv4(fv1, 2);
            const int dst_hi_row = (row < 16) ? row : (row + 16);
            const int dst_lo_row = (row < 16) ? (row + 16) : (row + 24);
            __stbl(reinterpret_cast<uint4*>(a.fn_bf16 + (dst_hi_row * RowVec8 + col8) * 8), hi4);
            __stbl(reinterpret_cast<uint4*>(a.fn_bf16 + (dst_lo_row * RowVec8 + col8) * 8), lo4);
        }
        if (split == 0 && a.weight_scaled != nullptr) {
            for (int wi8 = g_tid; wi8 < H / 8; wi8 += g_stride) {
                const uint4 raw = __ldbl(reinterpret_cast<const uint4*>(a.weight + wi8 * 8));
                const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&raw);
                const float ns = a.norm_scale;
                float sc[8];
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const float2 f2 = DG_BF1622FLOAT2(pairs[z]);
                    sc[z * 2]     = f2.x * ns;
                    sc[z * 2 + 1] = f2.y * ns;
                }
                const int iter = wi8 >> 5;
                const int lane_w = wi8 & 31;
                const int base = iter * 256 + lane_w * 4;
                *reinterpret_cast<float4*>(a.weight_scaled + base) = *reinterpret_cast<const float4*>(sc);
                *reinterpret_cast<float4*>(a.weight_scaled + base + 128) = *reinterpret_cast<const float4*>(sc + 4);
            }
            __threadfence();
        }
        phase_barrier_llc_u64<0>(a.split_counters, tid, 80 + split, true, ng_f);
    }

    __ppu_bfloat16* __restrict__ u_grp =
        reinterpret_cast<__ppu_bfloat16*>(a.partials) + int64_t(group_id) * (M * H);
    float* __restrict__ partials_grp =
        a.partials + int64_t((StaticNumGroups > 0) ? StaticNumGroups : num_groups) * (M * H / 2) + int64_t(group_id) * (S * M * P26);

    using primitives::ld_smem_v4;
    using primitives::st_smem_v4;
    auto smem_u32 = [](const void* ptr) -> uint32_t { return tix::SmemU32Addr(ptr); };
    auto bf2_u32 = [](float a0, float a1) -> uint32_t {
        const __ppu_bfloat162 p = DG_FLOATS2BF162_RN(a0, a1);
        return *reinterpret_cast<const uint32_t*>(&p);
    };

    const int full_waves = IsOneWave ? 1 : (num_mb / ((StaticNumGroups > 0) ? StaticNumGroups : num_groups));
    const int rem_mb = IsOneWave ? 0 : (num_mb - full_waves * ((StaticNumGroups > 0) ? StaticNumGroups : num_groups));
    if constexpr (!IsOneWave) {
        const long long dt = static_cast<long long>(group_id & 1) * static_cast<long long>(a.stagger_cycles);
        if (dt > 0LL) {
            if (tid == 0) { const long long t0 = clock64(); while (clock64() - t0 < dt) { __nanosleep(50); } }
            __syncthreads();
        }
    }

    int prio = 0;
    int L1 = rem_mb;
    int my_waves = 1;
    if constexpr (SchedMode == 0) {
        // General Phase-0-first priority ordering (fast 12-CTA CE P0 first when DieIsolated, then full-CE P0, then P1).
        // Never assigns L2 (+2 tail waves) to staggered Phase-1 groups, eliminating the +40 us Phase-1 straggler across all large M.
        constexpr int HalfGroups = StaticNumGroups / 2;
        const int ce_pos = (DieIsolated && group_id >= 64)
            ? ((group_id - 64) >> 1)
            : ((DieIsolated ? 6 : 0) + (group_id >> 1));
        prio = (group_id & 1) * HalfGroups + ce_pos;
        constexpr int SlowP1Start = DieIsolated ? 44 : HalfGroups;
        constexpr int L2Cap14 = DieIsolated ? 6 : (NumSMs / 6);
        constexpr int L2Cap20 = DieIsolated ? 12 : (NumSMs / 3);
        const int l2_cap = (full_waves >= 20) ? L2Cap20 : ((full_waves >= 14) ? L2Cap14 : 0);
        const int L2 = (rem_mb > SlowP1Start && l2_cap > 0) ? min(rem_mb - SlowP1Start, l2_cap) : 0;
        L1 = rem_mb - L2;
        my_waves = full_waves + (prio < L1 ? 1 : 0) + (prio < L2 ? 1 : 0);
    } else if constexpr (SchedMode == 1) {
        prio = (group_id & 1) * ((NumSMs + 1) / 2) + (group_id >> 1);
        my_waves = full_waves + (prio < L1 ? 1 : 0);
    }

    const int loop_waves = IsOneWave ? 1 : my_waves;
    #pragma unroll 1
    for (int wave_idx = 0; wave_idx < loop_waves; ++wave_idx) {
        int mb;
        if constexpr (IsOneWave) {
            mb = group_id;
        } else if constexpr (SchedMode == 1) {
            mb = (wave_idx < full_waves) ? (wave_idx * NumSMs + group_id) : (full_waves * NumSMs + prio);
        } else {
            if (wave_idx < full_waves) mb = wave_idx * StaticNumGroups + group_id;
            else if (wave_idx == full_waves) mb = full_waves * StaticNumGroups + prio;
            else mb = full_waves * StaticNumGroups + L1 + prio;
        }

        // ==================== PHASE 1 ====================
        {
            const int row_base = mb * M;
            const int rem_rows = TailRows ? min(M, tokens - row_base) : M;
            const auto* res_tile_ptr = a.residual + int64_t(row_base) * (4 * H);
            const auto* x_tile_ptr   = a.x + int64_t(row_base) * H;
            const auto* fn_ptr       = a.fn_bf16;
            auto* new_res_ptr        = a.new_residual;

            auto load_res_all = [&](int buf, int k_col) { aiu_load_res_all_k64<H, M, K, ASwizzle>(smem.p1.inputs[buf][0], res_tile_ptr, rem_rows, k_col); };
            auto load_x = [&](int buf, int k_col) { aiu_load_x_k64<H, M, K, ASwizzle>(smem.p1.x_scratch[buf], x_tile_ptr, rem_rows, k_col); };
#ifdef DG_MHC_SHARED_ADD
            // On the TC path the two x slots hold a pair, not alternating K tiles.
            auto load_pair = [&](int k_col) {
                load_x(0, k_col);
                aiu_load_x_k64<H, M, K, ASwizzle>(smem.p1.x_scratch[1],
                    a.shared_expert + int64_t(row_base) * H, rem_rows, k_col);
            };
#endif
            auto load_b_pair = [&](__ppu_bfloat16* dest, int k_off) { aiu_load_fn_pair_k64<H, K, ASwizzle, true>(dest, fn_ptr, k_off); };

            // =========================================================================
            // Symmetric 256T 2-barrier/kb Phase 1: weights[0..3] at B1, HOL-unblocked res+x(nxt) in Stage 1a, zero-nop stage2_1ki_asm
            // =========================================================================
            if (tid == 32) {
                load_res_all(0, begin * K);
#ifdef DG_MHC_SHARED_ADD
                if constexpr (!Fp32Res) {
                    load_pair(begin * K);
                } else {
                    load_x(0, begin * K);
                }
#else
                load_x(0, begin * K);
#endif
            }
            if (warp == 1) tix::LdgStsGroupCommit();

            const int w_grp = warp & 3;
            const int p_half = (warp >> 2) * 2;
            const int g = lane >> 2;
            const int s = lane & 3;
            const bool swap_b = ((g < 4) ^ (s == 1));
            uint32_t b0_arr[2], b1_arr[2], l0_arr[2], l1_arr[2];
            if constexpr (!Fp32Res) {
                #pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
                    const int pair_idx = p_half + pi;
                    const int b_tok = row_base + w_grp * 8 + pair_idx + (g >> 2) * 4;
                    const int b_route = g & 3;
                    float f0 = 0.f, f1 = 0.f;
                    if (!TailRows || b_tok < tokens) {
                        if (s == 0) {
                            f0 = a.post[int64_t(b_tok) * 4 + b_route];
                            f1 = a.comb[int64_t(b_tok) * 16 + 0 * 4 + b_route];
                        } else if (s == 1) {
                            f0 = a.comb[int64_t(b_tok) * 16 + 1 * 4 + b_route];
                            f1 = a.comb[int64_t(b_tok) * 16 + 2 * 4 + b_route];
                        } else if (s == 2) {
                            f0 = a.comb[int64_t(b_tok) * 16 + 3 * 4 + b_route];
                        }
                    }
                    const __ppu_bfloat162 bh_p = DG_FLOATS2BF162_RN(f0, f1);
                    const float2 bhf = DG_BF1622FLOAT2(bh_p);
                    const __ppu_bfloat162 bl_p = DG_FLOATS2BF162_RN(f0 - bhf.x, f1 - bhf.y);
                    const uint32_t bh = *reinterpret_cast<const uint32_t*>(&bh_p);
                    const uint32_t bl = *reinterpret_cast<const uint32_t*>(&bl_p);
                    b0_arr[pi] = swap_b ? bh : 0u;
                    b1_arr[pi] = swap_b ? 0u : bh;
                    l0_arr[pi] = swap_b ? bl : 0u;
                    l1_arr[pi] = swap_b ? 0u : bl;
                }
            }

            const int cw_row = w_grp * 8 + p_half + ((lane >> 3) & 1) + ((lane >> 4) << 2);
            const int cw_g = lane & 7;
            const int cw_tok = row_base + cw_row;
            const float4 pre_v = (!TailRows || cw_tok < tokens)
                ? *reinterpret_cast<const float4*>(a.pre + int64_t(cw_tok) * 4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 post_v = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 comb_r0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 comb_r1 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 comb_r2 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 comb_r3 = make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (Fp32Res) {
                if (!TailRows || cw_tok < tokens) {
                    post_v = *reinterpret_cast<const float4*>(a.post + int64_t(cw_tok) * 4);
                    const float* cp = a.comb + int64_t(cw_tok) * 16;
                    comb_r0 = *reinterpret_cast<const float4*>(cp + 0);
                    comb_r1 = *reinterpret_cast<const float4*>(cp + 4);
                    comb_r2 = *reinterpret_cast<const float4*>(cp + 8);
                    comb_r3 = *reinterpret_cast<const float4*>(cp + 12);
                }
            }

            const uint32_t base_off0 = uint32_t(w_grp * 1024 + g * 16) ^ ((warp >> 2) ? 0x120u : 0x000u);
            const uint32_t base_ld0  = (s == 1) ? (base_off0 ^ 0x240u) : base_off0;
            const uint32_t base_dst  = ((s < 2) ? base_off0 : (base_off0 ^ 0x240u)) ^ ((s & 1) ? 0x020u : 0x000u);
            const uint32_t src0_base0 = smem_u32((s == 0) ? smem.p1.x_scratch[0] : (s == 1) ? smem.p1.inputs[0][1] : smem.p1.inputs[0][3]);
            const uint32_t src1_base0 = smem_u32((s == 1) ? smem.p1.inputs[0][2] : smem.p1.inputs[0][0]);
            const uint32_t dst_e_base0 = smem_u32((s & 1) ? smem.p1.inputs[0][2] : smem.p1.inputs[0][0]);
            const uint32_t dst_o_base0 = smem_u32((s & 1) ? smem.p1.inputs[0][3] : smem.p1.inputs[0][1]);
#ifdef DG_MHC_SHARED_ADD
            const uint32_t src0_stride = (s == 0) ? 0u : uint32_t(4 * M * K * 2);
#else
            const uint32_t src0_stride = (s == 0) ? uint32_t(M * K * 2) : uint32_t(4 * M * K * 2);
#endif

            const int mw = warp >> 2;
            const int kw = warp & 3;
            const int tile_id = lane >> 3, lr = lane & 7;
            int a_row = mw * 16 + (tile_id & 1) * 8 + lr;
            int a_swz = (a_row & 7) * 8;
            int b16_n = (tile_id >> 1) * 8 + lr;
            int b16_swz = (b16_n & 7) * 8;
            int a_col = (kw * 16 + (tile_id >> 1) * 8) ^ a_swz;
            int b_col = (kw * 16 + (tile_id & 1) * 8) ^ b16_swz;
            // Pin the k-block loop invariants with a convergent warp shuffle on p76 (SchedMode==0)
            // so the backend cannot rematerialize them inside the hot loop; skip on SchedMode!=0
            // to keep S=4/S=8 + FuseFn within 128 VGPRs with zero local stack spill.
            if constexpr (SchedMode == 0) {
                a_row = __shfl_sync(0xffffffff, a_row, lane);
                a_swz = __shfl_sync(0xffffffff, a_swz, lane);
                b16_n = __shfl_sync(0xffffffff, b16_n, lane);
                b16_swz = __shfl_sync(0xffffffff, b16_swz, lane);
                a_col = __shfl_sync(0xffffffff, a_col, lane);
                b_col = __shfl_sync(0xffffffff, b_col, lane);
            }

            float acc[8] = {}, acc_tail[8] = {}, sq_mat[8] = {};
            float usq_acc = 0.f;

            #pragma unroll 1
            for (int kb = begin; kb < end; ++kb) {
                const int cur = (kb - begin) & 1;
                const int nxt = cur ^ 1;
                if (warp == 1) tix::LdgStsGroupWait<0>();
                __ppu_barrier_sync_defer(1, 256, 1);


                if (tid == 0) {
                    load_b_pair(smem.p1.weights[0], 0 * H + kb * K);
                    load_b_pair(smem.p1.weights[1], 1 * H + kb * K);
                    load_b_pair(smem.p1.weights[2], 2 * H + kb * K);
                    load_b_pair(smem.p1.weights[3], 3 * H + kb * K);
                }
                if (warp == 0) tix::LdgStsGroupCommit();

                if constexpr (Fp32Res) {
                    // Exact 24-bit FP32 FMA for new_residual (matching e04c9b1 t<=1024 precision with zero cancellation loss).
                    // Global stores + exact FP32 Pre-Mix + __stbl(u_grp) are overlapped with Stage 2 route==0 below.
                    const uint32_t smem_off = uint32_t(cw_row * K + ((cw_g ^ (cw_row & 7)) * 8)) * 2u;
                    uint4 rx = ld_smem_v4(smem_u32(smem.p1.x_scratch[cur]) + smem_off);
#ifdef DG_MHC_SHARED_ADD
                    rx = primitives::add_shared<H, TailRows>(rx, a, cw_tok, kb * K + cw_g * 8);
#endif
                    const uint4 r0 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][0]) + smem_off);
                    const uint4 r1 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][1]) + smem_off);
                    const uint4 r2 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][2]) + smem_off);
                    const uint4 r3 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][3]) + smem_off);
                    if (kb + 1 < end) {
                        if (tid == 32) {
                            load_res_all(nxt, (kb + 1) * K);
                            load_x(nxt, (kb + 1) * K);
                        }
                        if (warp == 1) tix::LdgStsGroupCommit();
                    }
                    const auto* px  = reinterpret_cast<const __ppu_bfloat162*>(&rx);
                    const auto* pr0 = reinterpret_cast<const __ppu_bfloat162*>(&r0);
                    const auto* pr1 = reinterpret_cast<const __ppu_bfloat162*>(&r1);
                    const auto* pr2 = reinterpret_cast<const __ppu_bfloat162*>(&r2);
                    const auto* pr3 = reinterpret_cast<const __ppu_bfloat162*>(&r3);
                    uint4 v0, v1, v2, v3;
                    auto* q0 = reinterpret_cast<__ppu_bfloat162*>(&v0);
                    auto* q1 = reinterpret_cast<__ppu_bfloat162*>(&v1);
                    auto* q2 = reinterpret_cast<__ppu_bfloat162*>(&v2);
                    auto* q3 = reinterpret_cast<__ppu_bfloat162*>(&v3);
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const float2 fx = prefill_bf162_to_float2(px[z]);
                        const float2 f0 = prefill_bf162_to_float2(pr0[z]);
                        const float2 f1 = prefill_bf162_to_float2(pr1[z]);
                        const float2 f2 = prefill_bf162_to_float2(pr2[z]);
                        const float2 f3 = prefill_bf162_to_float2(pr3[z]);
                        const float o0x = fmaf(comb_r3.x, f3.x, fmaf(comb_r2.x, f2.x, fmaf(comb_r1.x, f1.x, fmaf(comb_r0.x, f0.x, post_v.x * fx.x))));
                        const float o0y = fmaf(comb_r3.x, f3.y, fmaf(comb_r2.x, f2.y, fmaf(comb_r1.x, f1.y, fmaf(comb_r0.x, f0.y, post_v.x * fx.y))));
                        const float o1x = fmaf(comb_r3.y, f3.x, fmaf(comb_r2.y, f2.x, fmaf(comb_r1.y, f1.x, fmaf(comb_r0.y, f0.x, post_v.y * fx.x))));
                        const float o1y = fmaf(comb_r3.y, f3.y, fmaf(comb_r2.y, f2.y, fmaf(comb_r1.y, f1.y, fmaf(comb_r0.y, f0.y, post_v.y * fx.y))));
                        const float o2x = fmaf(comb_r3.z, f3.x, fmaf(comb_r2.z, f2.x, fmaf(comb_r1.z, f1.x, fmaf(comb_r0.z, f0.x, post_v.z * fx.x))));
                        const float o2y = fmaf(comb_r3.z, f3.y, fmaf(comb_r2.z, f2.y, fmaf(comb_r1.z, f1.y, fmaf(comb_r0.z, f0.y, post_v.z * fx.y))));
                        const float o3x = fmaf(comb_r3.w, f3.x, fmaf(comb_r2.w, f2.x, fmaf(comb_r1.w, f1.x, fmaf(comb_r0.w, f0.x, post_v.w * fx.x))));
                        const float o3y = fmaf(comb_r3.w, f3.y, fmaf(comb_r2.w, f2.y, fmaf(comb_r1.w, f1.y, fmaf(comb_r0.w, f0.y, post_v.w * fx.y))));
                        q0[z] = DG_FLOATS2BF162_RN(o0x, o0y);
                        q1[z] = DG_FLOATS2BF162_RN(o1x, o1y);
                        q2[z] = DG_FLOATS2BF162_RN(o2x, o2y);
                        q3[z] = DG_FLOATS2BF162_RN(o3x, o3y);
                    }
                    st_smem_v4(smem_u32(smem.p1.inputs[cur][0]) + smem_off, v0.x, v0.y, v0.z, v0.w);
                    st_smem_v4(smem_u32(smem.p1.inputs[cur][1]) + smem_off, v1.x, v1.y, v1.z, v1.w);
                    st_smem_v4(smem_u32(smem.p1.inputs[cur][2]) + smem_off, v2.x, v2.y, v2.z, v2.w);
                    st_smem_v4(smem_u32(smem.p1.inputs[cur][3]) + smem_off, v3.x, v3.y, v3.z, v3.w);
                } else {
                {
#ifdef DG_MHC_SHARED_ADD
                    // All lanes add one vector each; the s=0 readers are in the
                    // same warp, but not necessarily the lanes that wrote them.
                    const uint32_t off = uint32_t(cw_row * K + ((cw_g ^ (cw_row & 7)) * 8)) * 2u;
                    const auto dst = smem_u32(smem.p1.x_scratch[0]) + off;
                    const auto sum = primitives::add_bf16x8(ld_smem_v4(dst),
                        ld_smem_v4(smem_u32(smem.p1.x_scratch[1]) + off));
                    st_smem_v4(dst, sum.x, sum.y, sum.z, sum.w);
                    __syncwarp();
#endif
                    const uint32_t cur_in = cur ? uint32_t(4 * M * K * 2) : 0u;
                    const uint32_t tc_src0_base = src0_base0 + (cur ? src0_stride : 0u);
                    const uint32_t tc_src1_base = src1_base0 + cur_in;
                    const uint32_t tc_dst_even_base = dst_e_base0 + cur_in;
                    const uint32_t tc_dst_odd_base  = dst_o_base0 + cur_in;
                    #pragma unroll 2
                    for (int pi = 0; pi < 2; ++pi) {
                        const uint32_t swz_p = (pi == 0) ? 0x000u : 0x090u;
                        const uint32_t ld_o0 = base_ld0 ^ swz_p;
                        const uint32_t ld_o1 = ld_o0 ^ 0x240u;
                        const uint4 u0_a = ld_smem_v4(tc_src0_base + ld_o0);
                        const uint4 u0_b = ld_smem_v4(tc_src1_base + ld_o0);
                        const uint4 u1_a = ld_smem_v4(tc_src0_base + ld_o1);
                        const uint4 u1_b = ld_smem_v4(tc_src1_base + ld_o1);

                        if (pi == 0 && kb + 1 < end) {
                            if (tid == 32) {
                                load_res_all(nxt, (kb + 1) * K);
#ifndef DG_MHC_SHARED_ADD
                                load_x(nxt, (kb + 1) * K);
#endif
                            }
                            if (warp == 1) tix::LdgStsGroupCommit();
                        }
                        const uint32_t b0 = b0_arr[pi], b1 = b1_arr[pi];
                        const uint32_t l0 = l0_arr[pi], l1 = l1_arr[pi];
                        const uint32_t a00 = __byte_perm(u0_a.x, u0_b.x, 0x5410);
                        const uint32_t a01 = __byte_perm(u0_a.x, u0_b.x, 0x7632);
                        const uint32_t a02 = __byte_perm(u1_a.x, u1_b.x, 0x5410);
                        const uint32_t a03 = __byte_perm(u1_a.x, u1_b.x, 0x7632);
                        const uint32_t a10 = __byte_perm(u0_a.y, u0_b.y, 0x5410);
                        const uint32_t a11 = __byte_perm(u0_a.y, u0_b.y, 0x7632);
                        const uint32_t a12 = __byte_perm(u1_a.y, u1_b.y, 0x5410);
                        const uint32_t a13 = __byte_perm(u1_a.y, u1_b.y, 0x7632);
                        float d0=0.f,d1=0.f,d2=0.f,d3=0.f,e0=0.f,e1=0.f,e2=0.f,e3=0.f;
                        primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a00, a01, a02, a03, b0, b1);
                        primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a10, a11, a12, a13, b0, b1);
                        primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a00, a01, a02, a03, l0, l1);
                        primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a10, a11, a12, a13, l0, l1);
                        const uint32_t a20 = __byte_perm(u0_a.z, u0_b.z, 0x5410);
                        const uint32_t a21 = __byte_perm(u0_a.z, u0_b.z, 0x7632);
                        const uint32_t a22 = __byte_perm(u1_a.z, u1_b.z, 0x5410);
                        const uint32_t a23 = __byte_perm(u1_a.z, u1_b.z, 0x7632);
                        const uint32_t a30 = __byte_perm(u0_a.w, u0_b.w, 0x5410);
                        const uint32_t a31 = __byte_perm(u0_a.w, u0_b.w, 0x7632);
                        const uint32_t a32 = __byte_perm(u1_a.w, u1_b.w, 0x5410);
                        const uint32_t a33 = __byte_perm(u1_a.w, u1_b.w, 0x7632);
                        const uint32_t oe0 = bf2_u32(d0, d2), oo0 = bf2_u32(d1, d3);
                        const uint32_t oe1 = bf2_u32(e0, e2), oo1 = bf2_u32(e1, e3);
                        d0=0.f;d1=0.f;d2=0.f;d3=0.f;e0=0.f;e1=0.f;e2=0.f;e3=0.f;
                        primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a20, a21, a22, a23, b0, b1);
                        primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a30, a31, a32, a33, b0, b1);
                        primitives::mma_bf16_m16n8k16(d0, d1, d2, d3, a20, a21, a22, a23, l0, l1);
                        primitives::mma_bf16_m16n8k16(e0, e1, e2, e3, a30, a31, a32, a33, l0, l1);
                        const uint32_t oe2 = bf2_u32(d0, d2), oo2 = bf2_u32(d1, d3);
                        const uint32_t oe3 = bf2_u32(e0, e2), oo3 = bf2_u32(e1, e3);
                        const uint32_t dst_off = base_dst ^ swz_p;
                        st_smem_v4(tc_dst_even_base + dst_off, oe0, oe1, oe2, oe3);
                        st_smem_v4(tc_dst_odd_base  + dst_off, oo0, oo1, oo2, oo3);
                    }
                }

                __syncwarp();
                if (!TailRows || cw_tok < tokens) {
                    const uint32_t smem_off = uint32_t(cw_row * K + ((cw_g ^ (cw_row & 7)) * 8)) * 2u;
                    uint4 v0 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][0]) + smem_off);
                    uint4 v1 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][1]) + smem_off);
                    uint4 v2 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][2]) + (smem_off ^ 0x20u));
                    uint4 v3 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][3]) + (smem_off ^ 0x20u));
                    __ppu_bfloat16* nr_base = new_res_ptr + int64_t(cw_tok) * (4 * H) + kb * K + cw_g * 8;
                    tix::st_global_wt_v4(nr_base + H,     v1);
                    tix::st_global_wt_v4(nr_base,         v0);
                    tix::st_global_wt_v4(nr_base + 3 * H, v3);
                    tix::st_global_wt_v4(nr_base + 2 * H, v2);
                    const auto* p0 = reinterpret_cast<const __ppu_bfloat162*>(&v0);
                    const auto* p1 = reinterpret_cast<const __ppu_bfloat162*>(&v1);
                    const auto* p2 = reinterpret_cast<const __ppu_bfloat162*>(&v2);
                    const auto* p3 = reinterpret_cast<const __ppu_bfloat162*>(&v3);
                    uint4 vu;
                    auto* yv = reinterpret_cast<__ppu_bfloat162*>(&vu);
                    float uu = usq_acc;
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const float2 f0 = prefill_bf162_to_float2(p0[z]);
                        const float2 f1 = prefill_bf162_to_float2(p1[z]);
                        const float2 f2 = prefill_bf162_to_float2(p2[z]);
                        const float2 f3 = prefill_bf162_to_float2(p3[z]);
                        const float ux = fmaf(f3.x, pre_v.w, fmaf(f2.x, pre_v.z, fmaf(f1.x, pre_v.y, f0.x * pre_v.x)));
                        const float uy = fmaf(f3.y, pre_v.w, fmaf(f2.y, pre_v.z, fmaf(f1.y, pre_v.y, f0.y * pre_v.x)));
                        const __ppu_bfloat162 yb = DG_FLOATS2BF162_RN(ux, uy);
                        yv[z] = yb;
                        const float2 yf = prefill_bf162_to_float2(yb);
                        uu = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, uu));
                    }
                    usq_acc = uu;
                    __stbl(reinterpret_cast<uint4*>(u_grp + int64_t(cw_row) * H + kb * K + cw_g * 8), vu);
                }
                }

                // Barrier 2: wait weights[0..3]
                if (warp == 0) tix::LdgStsGroupWait<0>();
                __ppu_barrier_sync_defer(1, 256, 1);

#ifdef DG_MHC_SHARED_ADD
                if constexpr (!Fp32Res) {
                    // Barrier 2 retires all x reads. Stage 2 only consumes inputs,
                    // so warp 1 can now stage the next pair for the loop-top wait.
                    if (kb + 1 < end && warp == 1) {
                        if (tid == 32) load_pair((kb + 1) * K);
                        tix::LdgStsGroupCommit();
                    }
                }
#endif
                #pragma unroll
                for (int route = 0; route < 4; ++route) {
                    const __ppu_bfloat16* sA = smem.p1.inputs[cur][route];
                    const __ppu_bfloat16* sB = smem.p1.weights[route];
                    stage2_1ki_asm(sq_mat, acc, acc_tail,
                        smem_u32(sA + a_row * K + ((!Fp32Res && route >= 2) ? (a_col ^ 16) : a_col)),
                        smem_u32(sB + b16_n * K + b_col),
                        smem_u32(sB + 16 * K + b16_n * K + b_col),
                        smem_u32(sB + 32 * K + b16_n * K + b_col));
                    if constexpr (Fp32Res) {
                        if (route == 0 && (!TailRows || cw_tok < tokens)) {
                            const uint32_t smem_off = uint32_t(cw_row * K + ((cw_g ^ (cw_row & 7)) * 8)) * 2u;
                            const uint4 v0 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][0]) + smem_off);
                            const uint4 v1 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][1]) + smem_off);
                            const uint4 v2 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][2]) + smem_off);
                            const uint4 v3 = ld_smem_v4(smem_u32(smem.p1.inputs[cur][3]) + smem_off);
                            __ppu_bfloat16* nr_base = new_res_ptr + int64_t(cw_tok) * (4 * H) + kb * K + cw_g * 8;
                            tix::st_global_wt_v4(nr_base + H,     v1);
                            tix::st_global_wt_v4(nr_base,         v0);
                            tix::st_global_wt_v4(nr_base + 3 * H, v3);
                            tix::st_global_wt_v4(nr_base + 2 * H, v2);
                            const auto* p0 = reinterpret_cast<const __ppu_bfloat162*>(&v0);
                            const auto* p1 = reinterpret_cast<const __ppu_bfloat162*>(&v1);
                            const auto* p2 = reinterpret_cast<const __ppu_bfloat162*>(&v2);
                            const auto* p3 = reinterpret_cast<const __ppu_bfloat162*>(&v3);
                            uint4 vu;
                            auto* yv = reinterpret_cast<__ppu_bfloat162*>(&vu);
                            float uu = usq_acc;
                            #pragma unroll
                            for (int z = 0; z < 4; ++z) {
                                const float2 f0 = prefill_bf162_to_float2(p0[z]);
                                const float2 f1 = prefill_bf162_to_float2(p1[z]);
                                const float2 f2 = prefill_bf162_to_float2(p2[z]);
                                const float2 f3 = prefill_bf162_to_float2(p3[z]);
                                const float ux = fmaf(f3.x, pre_v.w, fmaf(f2.x, pre_v.z, fmaf(f1.x, pre_v.y, f0.x * pre_v.x)));
                                const float uy = fmaf(f3.y, pre_v.w, fmaf(f2.y, pre_v.z, fmaf(f1.y, pre_v.y, f0.y * pre_v.x)));
                                const __ppu_bfloat162 yb = DG_FLOATS2BF162_RN(ux, uy);
                                yv[z] = yb;
                                const float2 yf = prefill_bf162_to_float2(yb);
                                uu = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, uu));
                            }
                            usq_acc = uu;
                            __stbl(reinterpret_cast<uint4*>(u_grp + int64_t(cw_row) * H + kb * K + cw_g * 8), vu);
                        }
                    }
                }
            }

            __ppu_barrier_sync_defer(0, 256, 1);
            auto* red = reinterpret_cast<float (*)[M][P26]>(&smem.p1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = mw * 16 + (i & 1) * 8 + g;
                const int c = (i >> 1) * 8 + s * 2;
                red[kw][row][c]     = acc[i * 2];
                red[kw][row][c + 1] = acc[i * 2 + 1];
            }
            red[kw][mw * 16 + g][16 + s * 2]         = acc_tail[0] + acc_tail[4];
            red[kw][mw * 16 + g][16 + s * 2 + 1]     = acc_tail[1] + acc_tail[5];
            red[kw][mw * 16 + 8 + g][16 + s * 2]     = acc_tail[2] + acc_tail[6];
            red[kw][mw * 16 + 8 + g][16 + s * 2 + 1] = acc_tail[3] + acc_tail[7];
            if (s == (g >> 1)) {
                red[kw][mw * 16 + g][24]     = (g & 1) ? sq_mat[1]  : sq_mat[0];
                red[kw][mw * 16 + 8 + g][24] = (g & 1) ? sq_mat[7]  : sq_mat[6];
            }
            {
                float uu = usq_acc;
                uu += __shfl_xor_sync(0xffffffff, uu, 1);
                uu += __shfl_xor_sync(0xffffffff, uu, 2);
                uu += __shfl_xor_sync(0xffffffff, uu, 4);
                if ((lane & 7) == 0) {
                    red[0][cw_row][25] = uu;
                    red[1][cw_row][25] = 0.f;
                    red[2][cw_row][25] = 0.f;
                    red[3][cw_row][25] = 0.f;
                }
            }
            float* p_dst = partials_grp + split * (M * P26);
            __ppu_barrier_sync_defer(0, 256, 1);
            for (int idx = tid; idx < M * P26; idx += 256) {
                const int r = idx / P26;
                const int c = idx % P26;
                __stbl(p_dst + r * P26 + c, red[0][r][c] + red[1][r][c] + red[2][r][c] + red[3][r][c]);
            }
        } // end Phase 1

        phase_barrier_llc_u64<S>(a.counters, tid, group_id, true);

        // ==================== PHASE 2 (All 8 warps = 256T!) ====================
        {
            constexpr bool NeedSecondPass = StoreFP8 && PerTokenFP8;
            static constexpr bool CompactTokenOnly = (!StoreBF16 && StoreFP8 && PerTokenFP8 && !StoreFP4);
            static constexpr bool StageWeights = (S == 2) && NeedSecondPass && StoreBF16 && !StoreFP4;
            static constexpr int RegVectors = StageWeights ? 10 : (CompactTokenOnly ? 4 : 5);
            auto* p2_extra = reinterpret_cast<uint4 (*)[256]>(&smem);
            int p2_tid = tid;
            int p2_mb = mb;
            asm volatile("" : "+r"(p2_tid), "+r"(p2_mb));
            const int p2_warp = p2_tid >> 5;
            const int p2_lane = p2_tid & 31;
            const int h_lane = p2_lane * 8;
            const float sink_eps = a.sink_eps;
            const float* __restrict__ w_ptr = a.weight_scaled;
            __ppu_bfloat16* __restrict__ y_base = a.y;
            uint8_t* __restrict__ y_fp8_base = a.y_fp8;
            uint8_t* __restrict__ y_fp4_base = a.y_fp4;
            uint8_t* sf_row = smem.p2.sf[p2_warp];
            uint8_t* sf_ptr = &sf_row[p2_lane >> 2];
            float* w_smem = reinterpret_cast<float*>(&p2_extra[10][0]);
            if constexpr (StageWeights) {
                #pragma unroll
                for (int c = 0; c < H / 1024; ++c) {
                    const int idx = (c * 256 + p2_tid) * 4;
                    const float4 wv = *reinterpret_cast<const float4*>(w_ptr + idx);
                    st_smem_v4(smem_u32(w_smem + idx), __float_as_uint(wv.x), __float_as_uint(wv.y),
                               __float_as_uint(wv.z), __float_as_uint(wv.w));
                }
            }
            const float* w_eff = StageWeights ? w_smem : w_ptr;

            auto write_fp8_fp4_vec = [&](uint32_t biased_exp, uint8_t* fp8_dst, uint8_t* fp4_dst,
                                         uint4 v_out, float inv) {
                const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&v_out);
                const float2 f0 = DG_BF1622FLOAT2(pairs[0]);
                const float2 f1 = DG_BF1622FLOAT2(pairs[1]);
                const float2 f2 = DG_BF1622FLOAT2(pairs[2]);
                const float2 f3 = DG_BF1622FLOAT2(pairs[3]);
                if constexpr (StoreFP8) {
                    uint2 packed;
                    packed.x = __hg_fp8x4_e4m3(make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv)).__x;
                    packed.y = __hg_fp8x4_e4m3(make_float4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv)).__x;
                    tix::st_global_wt_v2(fp8_dst, packed);
                }
                if constexpr (StoreFP4) {
                    const float scale_f32 = __uint_as_float((254u - biased_exp) << 23);
                    const uint32_t fp4_word = tix::cvt_rte_fp4x8_f32_packed(
                        f0.x * scale_f32, f0.y * scale_f32, f1.x * scale_f32, f1.y * scale_f32,
                        f2.x * scale_f32, f2.y * scale_f32, f3.x * scale_f32, f3.y * scale_f32);
                    tix::st_global_wt_u32(fp4_dst, fp4_word);
                }
            };

            uint4 token_values[NeedSecondPass ? RegVectors : 1];
            bool has_prev = false;
            uint8_t* prev_fp8_dst = nullptr;
            uint8_t* prev_fp4_dst = nullptr;
            float prev_inv = 0.f;

            if constexpr (S == 2) {
                const int row0 = split * 16 + p2_warp;
                const int row1 = split * 16 + 8 + p2_warp;
                const int t0 = p2_mb * M + row0;
                const int t1 = p2_mb * M + row1;
                const bool valid0 = !TailRows || t0 < tokens;
                const bool valid1 = !TailRows || t1 < tokens;

                float norm_inv0 = 0.f, norm_inv1 = 0.f, c_dual = 0.f;
                {
                    float v0 = 0.f, v1 = 0.f;
                    if (p2_lane < 26) {
                        const float* p_tok0 = partials_grp + row0 * P26;
                        const float* p_tok1 = partials_grp + row1 * P26;
                        v0 = __ldbl(p_tok0 + 0 * M * P26 + p2_lane) + __ldbl(p_tok0 + 1 * M * P26 + p2_lane);
                        v1 = __ldbl(p_tok1 + 0 * M * P26 + p2_lane) + __ldbl(p_tok1 + 1 * M * P26 + p2_lane);
                    }
                    const float sq0 = __shfl_sync(0xffffffff, v0, 24);
                    const float usq0 = __shfl_sync(0xffffffff, v0, 25);
                    const float sq1 = __shfl_sync(0xffffffff, v1, 24);
                    const float usq1 = __shfl_sync(0xffffffff, v1, 25);
                    const float coeff_inv0 = rsqrtf(sq0 / float(4 * H) + a.hc_eps);
                    const float coeff_inv1 = rsqrtf(sq1 / float(4 * H) + a.hc_eps);
                    norm_inv0 = rsqrtf(usq0 / float(H) + a.norm_eps);
                    norm_inv1 = rsqrtf(usq1 / float(H) + a.norm_eps);
                    asm volatile("" : "+f"(norm_inv0), "+f"(norm_inv1));

                    float vs0 = 0.f, vs1 = 0.f;
                    if (p2_lane < 24) {
                        const float sc = a.scales[p2_lane < 4 ? 0 : p2_lane < 8 ? 1 : 2];
                        const float bs = a.bases[p2_lane];
                        vs0 = fmaf(v0 * coeff_inv0, sc, bs);
                        vs1 = fmaf(v1 * coeff_inv1, sc, bs);
                    }
                    if (p2_lane < 8) {
                        if (valid0) {
                            const float sig0 = __ppu_sgmdf(vs0);
                            if (p2_lane < 4) a.new_pre[int64_t(t0) * 4 + p2_lane] = sig0 + a.pre_eps;
                            else a.new_post[int64_t(t0) * 4 + p2_lane - 4] = sig0 * a.post_scale;
                        }
                        if (valid1) {
                            const float sig1 = __ppu_sgmdf(vs1);
                            if (p2_lane < 4) a.new_pre[int64_t(t1) * 4 + p2_lane] = sig1 + a.pre_eps;
                            else a.new_post[int64_t(t1) * 4 + p2_lane - 4] = sig1 * a.post_scale;
                        }
                    }
                    const int src_lane = (p2_lane & 15) + 8;
                    const float c0_init = __shfl_sync(0xffffffff, vs0, src_lane);
                    const float c1_init = __shfl_sync(0xffffffff, vs1, src_lane);
                    c_dual = (p2_lane < 16) ? c0_init : c1_init;
                    float mx = fmaxf(c_dual, __shfl_xor_sync(0xffffffff, c_dual, 1, 16));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2, 16));
                    c_dual = expf(c_dual - mx);
                    float sum = c_dual + __shfl_xor_sync(0xffffffff, c_dual, 1, 16);
                    sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
                    c_dual = fmaf(c_dual, __ppu_rcpf(sum), sink_eps);
                }

                auto run_tok = [&](int row, float norm_inv, auto has_prev_tag, auto run_sink_tag) {
                    constexpr bool HasPrevConst = decltype(has_prev_tag)::value;
                    constexpr bool RunSinkConst = decltype(run_sink_tag)::value;
                    const int t = p2_mb * M + row;
                    const bool valid = !TailRows || t < tokens;
                    const auto* u_row = u_grp + int64_t(row) * H + h_lane;
                    auto* y_row = StoreBF16 ? (y_base + int64_t(valid ? t : (tokens - 1)) * H + h_lane) : nullptr;
                    uint8_t* fp4_row = StoreFP4 ? (y_fp4_base + int64_t(valid ? t : (tokens - 1)) * (H / 2) + (h_lane >> 1)) : nullptr;

                    uint4 in0 = __ldbl(reinterpret_cast<const uint4*>(u_row + 0 * 256));
                    uint4 in1 = __ldbl(reinterpret_cast<const uint4*>(u_row + 1 * 256));
                    uint4 in2 = {};
                    uint4 in3 = {};
                    float4 w0_p = {}, w1_p = {};
                    if constexpr (!CompactTokenOnly) {
                        in2 = __ldbl(reinterpret_cast<const uint4*>(u_row + 2 * 256));
                        if constexpr (!HasPrevConst) {
                            in3 = __ldbl(reinterpret_cast<const uint4*>(u_row + 3 * 256));
                        }
                        const int w_base = p2_lane * 4;
                        w0_p = *reinterpret_cast<const float4*>(w_eff + w_base);
                        w1_p = *reinterpret_cast<const float4*>(w_eff + w_base + 128);
                    }

                    float c = c_dual;
                    uint32_t token_amax_u = 0u;
                    uint32_t cur_old_be = 0u;
                    if constexpr (HasPrevConst && StoreFP4) {
                        cur_old_be = sf_ptr[0];
                    }
                    #pragma unroll
                    for (int iter = 0; iter < Iters; ++iter) {
                        float4 w0, w1;
                        if constexpr (CompactTokenOnly) {
                            const int w_base = iter * 256 + p2_lane * 4;
                            w0 = *reinterpret_cast<const float4*>(w_ptr + w_base);
                            w1 = *reinterpret_cast<const float4*>(w_ptr + w_base + 128);
                        } else {
                            w0 = w0_p; w1 = w1_p;
                        }
                        const uint4 input = CompactTokenOnly
                            ? (((iter & 1) == 0) ? in0 : in1)
                            : ((!HasPrevConst)
                                ? (((iter & 3) == 0) ? in0 : (((iter & 3) == 1) ? in1 : (((iter & 3) == 2) ? in2 : in3)))
                                : ((iter % 3 == 0) ? in0 : ((iter % 3 == 1) ? in1 : in2)));
                        if constexpr (RunSinkConst) {
                            if (iter > 0) {
                                c = mhc_sinkhorn_row_norm(c, sink_eps);
                            }
                        }
                        if constexpr (HasPrevConst) {
                            const uint4 old_v = (iter < RegVectors) ? token_values[iter] : p2_extra[iter - RegVectors][p2_tid];
                            uint32_t be_now = 0u;
                            if constexpr (StoreFP4) {
                                be_now = cur_old_be;
                                if (iter + 1 < Iters) cur_old_be = sf_ptr[(iter + 1) * 8];
                            }
                            write_fp8_fp4_vec(be_now, prev_fp8_dst + iter * 256,
                                              StoreFP4 ? (prev_fp4_dst + iter * 128) : nullptr,
                                              old_v, prev_inv);
                        }
                        const uint4 output = mhc_rmsnorm_vec8(input, norm_inv, w0, w1);
                        if constexpr (StoreBF16) {
                            if (valid) tix::st_global_wt_v4(y_row + iter * 256, output);
                        }
                        if constexpr (CompactTokenOnly) {
                            if (iter + 2 < Iters) {
                                uint4 nxt_in = __ldbl(reinterpret_cast<const uint4*>(u_row + (iter + 2) * 256));
                                if ((iter & 1) == 0) in0 = nxt_in;
                                else in1 = nxt_in;
                            }
                        } else if constexpr (!HasPrevConst) {
                            if (iter + 1 < Iters) {
                                const int w_base = (iter + 1) * 256 + p2_lane * 4;
                                w0_p = *reinterpret_cast<const float4*>(w_eff + w_base);
                                w1_p = *reinterpret_cast<const float4*>(w_eff + w_base + 128);
                            }
                            if (iter + 4 < Iters) {
                                uint4 nxt_in = __ldbl(reinterpret_cast<const uint4*>(u_row + (iter + 4) * 256));
                                if ((iter & 3) == 0) in0 = nxt_in;
                                else if ((iter & 3) == 1) in1 = nxt_in;
                                else if ((iter & 3) == 2) in2 = nxt_in;
                                else in3 = nxt_in;
                            }
                        } else {
                            if (iter + 1 < Iters) {
                                const int w_base = (iter + 1) * 256 + p2_lane * 4;
                                w0_p = *reinterpret_cast<const float4*>(w_eff + w_base);
                                w1_p = *reinterpret_cast<const float4*>(w_eff + w_base + 128);
                            }
                            if (iter + 3 < Iters) {
                                uint4 nxt_in = __ldbl(reinterpret_cast<const uint4*>(u_row + (iter + 3) * 256));
                                if (iter % 3 == 0) in0 = nxt_in;
                                else if (iter % 3 == 1) in1 = nxt_in;
                                else in2 = nxt_in;
                            }
                        }
                        if constexpr (NeedSecondPass) {
                            const uint32_t local_amax = bf16x8_amax_u16(output);
                            token_amax_u = max(token_amax_u, local_amax);
                            if constexpr (StoreFP4) {
                                const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                                if ((p2_lane & 3) == 0) sf_ptr[iter * 8] = static_cast<uint8_t>(biased_exp);
                            }
                            if (iter < RegVectors) token_values[iter] = output;
                            else p2_extra[iter - RegVectors][p2_tid] = output;
                        } else if constexpr (StoreFP4) {
                            const uint32_t local_amax = bf16x8_amax_u16(output);
                            const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                            if ((p2_lane & 3) == 0) sf_ptr[iter * 8] = static_cast<uint8_t>(biased_exp);
                            if (valid) {
                                write_fp8_fp4_vec(biased_exp, nullptr, fp4_row + iter * 128, output, 0.f);
                            }
                        }

                        if constexpr (RunSinkConst) {
                            c = mhc_sinkhorn_col_norm(c, sink_eps);
                        }
                    }

                    if constexpr (RunSinkConst) {
                        if (p2_lane < 16) {
                            if (valid0) a.new_comb[int64_t(t0) * 16 + p2_lane] = c;
                        } else {
                            if (valid1) a.new_comb[int64_t(t1) * 16 + (p2_lane - 16)] = c;
                        }
                    }

                    if constexpr (NeedSecondPass) {
                        if (valid) {
                            if constexpr (StoreFP4) {
                                mhc_store_fp4_sf_full<H>(a.y_fp4_sf, sf_row, t, p2_lane);
                            }
                            #pragma unroll
                            for (int shift = 1; shift < 32; shift <<= 1) {
                                token_amax_u = max(token_amax_u, __shfl_xor_sync(0xffffffff, token_amax_u, shift));
                            }
                            float scale;
                            compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(static_cast<uint16_t>(token_amax_u))), scale, prev_inv);
                            if (p2_lane == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t) * a.sf_stride_token] = scale;
                            prev_fp8_dst = y_fp8_base + int64_t(t) * H + h_lane;
                            if constexpr (StoreFP4) {
                                prev_fp4_dst = y_fp4_base + int64_t(t) * (H / 2) + (h_lane >> 1);
                            }
                            has_prev = true;
                        } else {
                            has_prev = false;
                        }
                    } else if constexpr (StoreFP4) {
                        if (valid) {
                            mhc_store_fp4_sf_full<H>(a.y_fp4_sf, sf_row, t, p2_lane);
                        }
                    }
                };

                if constexpr (StageWeights) {
                    __syncthreads();
                }
                run_tok(row0, norm_inv0, std::false_type{}, std::true_type{});
                if constexpr (NeedSecondPass) {
                    if (!TailRows || has_prev) {
                        run_tok(row1, norm_inv1, std::true_type{}, std::false_type{});
                    } else {
                        run_tok(row1, norm_inv1, std::false_type{}, std::false_type{});
                    }
                } else {
                    run_tok(row1, norm_inv1, std::false_type{}, std::false_type{});
                }
            } else if constexpr (S == 4) {
                // 1 token/warp (8 tokens per split x 4 splits = 32 tokens/group), LaneContig weight_scaled.
                const int row0 = split * 8 + p2_warp;
                const int t0 = p2_mb * M + row0;
                const bool valid0 = !TailRows || t0 < tokens;

                float v0 = 0.f;
                if (p2_lane < 26) {
                    const float* p_tok0 = partials_grp + row0 * P26;
                    v0 = __ldbl(p_tok0 + 0 * M * P26 + p2_lane)
                       + __ldbl(p_tok0 + 1 * M * P26 + p2_lane)
                       + __ldbl(p_tok0 + 2 * M * P26 + p2_lane)
                       + __ldbl(p_tok0 + 3 * M * P26 + p2_lane);
                }
                const float sq0 = __shfl_sync(0xffffffff, v0, 24);
                const float usq0 = __shfl_sync(0xffffffff, v0, 25);
                float norm_inv0 = rsqrtf(usq0 / float(H) + a.norm_eps);
                asm volatile("" : "+f"(norm_inv0));
                float c = mhc_sinkhorn_init_1tok(v0, sq0, p2_lane, t0, valid0, H, a);

                const auto* u_row = u_grp + int64_t(row0) * H + h_lane;
                auto* y_row = StoreBF16 ? (y_base + int64_t(valid0 ? t0 : (tokens - 1)) * H + h_lane) : nullptr;
                uint8_t* fp4_row = StoreFP4 ? (y_fp4_base + int64_t(valid0 ? t0 : (tokens - 1)) * (H / 2) + (h_lane >> 1)) : nullptr;
                uint4 in0 = __ldbl(reinterpret_cast<const uint4*>(u_row + 0 * 256));
                uint4 in1 = __ldbl(reinterpret_cast<const uint4*>(u_row + 1 * 256));
                uint4 in2 = __ldbl(reinterpret_cast<const uint4*>(u_row + 2 * 256));
                uint4 in3 = __ldbl(reinterpret_cast<const uint4*>(u_row + 3 * 256));
                float4 w0_p = *reinterpret_cast<const float4*>(w_ptr + p2_lane * 4);
                float4 w1_p = *reinterpret_cast<const float4*>(w_ptr + p2_lane * 4 + 128);
                uint32_t token_amax_u = 0u;

                #pragma unroll
                for (int iter = 0; iter < Iters; ++iter) {
                    const float4 w0 = w0_p, w1 = w1_p;
                    const uint4 input = ((iter & 3) == 0) ? in0 : (((iter & 3) == 1) ? in1 : (((iter & 3) == 2) ? in2 : in3));
                    if (iter > 0) {
                        c = mhc_sinkhorn_row_norm(c, sink_eps);
                    }
                    const uint4 output = mhc_rmsnorm_vec8(input, norm_inv0, w0, w1);
                    if constexpr (StoreBF16) {
                        if (valid0) tix::st_global_wt_v4(y_row + iter * 256, output);
                    }
                    if (iter + 1 < Iters) {
                        const int w_base = (iter + 1) * 256 + p2_lane * 4;
                        w0_p = *reinterpret_cast<const float4*>(w_ptr + w_base);
                        w1_p = *reinterpret_cast<const float4*>(w_ptr + w_base + 128);
                    }
                    if (iter + 4 < Iters) {
                        uint4 nxt_in = __ldbl(reinterpret_cast<const uint4*>(u_row + (iter + 4) * 256));
                        if ((iter & 3) == 0) in0 = nxt_in;
                        else if ((iter & 3) == 1) in1 = nxt_in;
                        else if ((iter & 3) == 2) in2 = nxt_in;
                        else in3 = nxt_in;
                    }
                    if constexpr (NeedSecondPass) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        token_amax_u = max(token_amax_u, local_amax);
                        if constexpr (StoreFP4) {
                            const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                            if ((p2_lane & 3) == 0) sf_ptr[iter * 8] = static_cast<uint8_t>(biased_exp);
                        }
                        if (iter < RegVectors) token_values[iter] = output;
                        else p2_extra[iter - RegVectors][p2_tid] = output;
                    } else if constexpr (StoreFP4) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                        if ((p2_lane & 3) == 0) sf_ptr[iter * 8] = static_cast<uint8_t>(biased_exp);
                        if (valid0) {
                            write_fp8_fp4_vec(biased_exp, nullptr, fp4_row + iter * 128, output, 0.f);
                        }
                    }
                    {
                        c = mhc_sinkhorn_col_norm(c, sink_eps);
                    }
                }
                if (p2_lane < 16 && valid0) a.new_comb[int64_t(t0) * 16 + p2_lane] = c;
                if constexpr (NeedSecondPass) {
                    if (valid0) {
                        if constexpr (StoreFP4) {
                            mhc_store_fp4_sf_full<H>(a.y_fp4_sf, sf_row, t0, p2_lane);
                        }
                        #pragma unroll
                        for (int shift = 1; shift < 32; shift <<= 1) {
                            token_amax_u = max(token_amax_u, __shfl_xor_sync(0xffffffff, token_amax_u, shift));
                        }
                        float scale;
                        compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(static_cast<uint16_t>(token_amax_u))), scale, prev_inv);
                        if (p2_lane == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t0) * a.sf_stride_token] = scale;
                        prev_fp8_dst = y_fp8_base + int64_t(t0) * H + h_lane;
                        if constexpr (StoreFP4) prev_fp4_dst = y_fp4_base + int64_t(t0) * (H / 2) + (h_lane >> 1);
                        has_prev = true;
                    }
                } else if constexpr (StoreFP4) {
                    if (valid0) {
                        mhc_store_fp4_sf_full<H>(a.y_fp4_sf, sf_row, t0, p2_lane);
                    }
                }
            } else if constexpr (S == 16) {
                // S == 16: 2 tokens/CTA, 4 warps/token (qtr=0..3 owns 5 iters each -> 100% registers for RegVectors=5).
                const int tok_local = p2_warp >> 2;
                const int qtr = p2_warp & 3;
                const int iter_base = qtr * 5;
                const int row0 = split * 2 + tok_local;
                const int t0 = p2_mb * M + row0;
                const bool valid0 = !TailRows || t0 < tokens;

                float v0 = 0.f;
                const float* p_tok0 = partials_grp + row0 * P26;
                if (qtr == 0) {
                    if (p2_lane < 26) {
                        #pragma unroll
                        for (int sp = 0; sp < 16; ++sp) {
                            v0 += __ldbl(p_tok0 + sp * M * P26 + p2_lane);
                        }
                    }
                } else {
                    if (p2_lane == 25) {
                        #pragma unroll
                        for (int sp = 0; sp < 16; ++sp) {
                            v0 += __ldbl(p_tok0 + sp * M * P26 + 25);
                        }
                    }
                }
                const float sq0 = (qtr == 0) ? __shfl_sync(0xffffffff, v0, 24) : 0.f;
                const float usq0 = __shfl_sync(0xffffffff, v0, 25);
                float norm_inv0 = rsqrtf(usq0 / float(H) + a.norm_eps);
                asm volatile("" : "+f"(norm_inv0));

                float c = (qtr == 0) ? mhc_sinkhorn_init_1tok(v0, sq0, p2_lane, t0, valid0, H, a) : 0.f;

                uint8_t* sf_tok_row = smem.p2.sf[tok_local];
                uint8_t* sf_qtr_ptr = &sf_tok_row[iter_base * 8 + (p2_lane >> 2)];
                const auto* u_row = u_grp + int64_t(row0) * H + iter_base * 256 + h_lane;
                auto* y_row = StoreBF16 ? (y_base + int64_t(valid0 ? t0 : (tokens - 1)) * H + iter_base * 256 + h_lane) : nullptr;
                uint8_t* fp4_row = StoreFP4 ? (y_fp4_base + int64_t(valid0 ? t0 : (tokens - 1)) * (H / 2) + iter_base * 128 + (h_lane >> 1)) : nullptr;
                uint4 in0 = __ldbl(reinterpret_cast<const uint4*>(u_row + 0 * 256));
                uint4 in1 = __ldbl(reinterpret_cast<const uint4*>(u_row + 1 * 256));
                uint4 in2 = __ldbl(reinterpret_cast<const uint4*>(u_row + 2 * 256));
                uint4 in3 = __ldbl(reinterpret_cast<const uint4*>(u_row + 3 * 256));
                uint4 in4 = __ldbl(reinterpret_cast<const uint4*>(u_row + 4 * 256));
                uint32_t token_amax_u = 0u;
                uint32_t bexp_q[5];

                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const int w_base = (iter_base + k) * 256 + p2_lane * 4;
                    const float4 w0 = *reinterpret_cast<const float4*>(w_ptr + w_base);
                    const float4 w1 = *reinterpret_cast<const float4*>(w_ptr + w_base + 128);
                    const uint4 input = (k == 0) ? in0 : (k == 1) ? in1 : (k == 2) ? in2 : (k == 3) ? in3 : in4;
                    const uint4 output = mhc_rmsnorm_vec8(input, norm_inv0, w0, w1);
                    if constexpr (StoreBF16) {
                        if (valid0) tix::st_global_wt_v4(y_row + k * 256, output);
                    }
                    if constexpr (NeedSecondPass) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        token_amax_u = max(token_amax_u, local_amax);
                        if constexpr (StoreFP4) {
                            const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                            bexp_q[k] = biased_exp;
                            if ((p2_lane & 3) == 0) sf_qtr_ptr[k * 8] = static_cast<uint8_t>(biased_exp);
                        }
                        if (k < RegVectors) token_values[k] = output;
                        else p2_extra[k - RegVectors][p2_tid] = output;
                    } else if constexpr (StoreFP4) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                        if ((p2_lane & 3) == 0) sf_qtr_ptr[k * 8] = static_cast<uint8_t>(biased_exp);
                        if (valid0) write_fp8_fp4_vec(biased_exp, nullptr, fp4_row + k * 128, output, 0.f);
                    }
                    if (qtr == 0) {
                        #pragma unroll
                        for (int si = 0; si < 4; ++si) {
                            if (k > 0 || si > 0) {
                                c = mhc_sinkhorn_row_norm(c, sink_eps);
                            }
                            c = mhc_sinkhorn_col_norm(c, sink_eps);
                        }
                    }
                }
                if (qtr == 0 && p2_lane < 16 && valid0) a.new_comb[int64_t(t0) * 16 + p2_lane] = c;
                if constexpr (StoreFP4) {
                    if (valid0) {
                        __syncwarp();
                        if (p2_lane < 10) {
                            uint32_t* sf_dst = a.y_fp4_sf + int64_t(t0) * (H / 128) + qtr * 10;
                            const uint32_t sf_word = *reinterpret_cast<const uint32_t*>(sf_tok_row + (qtr * 10 + p2_lane) * 4);
                            tix::st_global_cs_u32(sf_dst + p2_lane, sf_word);
                        }
                    }
                }
                if constexpr (NeedSecondPass) {
                    #pragma unroll
                    for (int shift = 1; shift < 32; shift <<= 1) {
                        token_amax_u = max(token_amax_u, __shfl_xor_sync(0xffffffff, token_amax_u, shift));
                    }
                    if (p2_lane == 0) reinterpret_cast<uint32_t*>(smem.p2.amax)[tok_local * 4 + qtr] = token_amax_u;
                    __ppu_barrier_sync_defer(0, 256, 1);
                    if (valid0) {
                        const uint32_t* am = reinterpret_cast<const uint32_t*>(smem.p2.amax) + tok_local * 4;
                        const uint32_t full_amax_u = max(max(am[0], am[1]), max(am[2], am[3]));
                        float scale, inv_s;
                        compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(static_cast<uint16_t>(full_amax_u))), scale, inv_s);
                        if (qtr == 0 && p2_lane == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t0) * a.sf_stride_token] = scale;
                        uint8_t* fp8_dst = StoreFP8 ? (y_fp8_base + int64_t(t0) * H + iter_base * 256 + h_lane) : nullptr;
                        uint8_t* fp4_dst = StoreFP4 ? (y_fp4_base + int64_t(t0) * (H / 2) + iter_base * 128 + (h_lane >> 1)) : nullptr;
                        #pragma unroll
                        for (int k = 0; k < 5; ++k) {
                            const uint4 v = (k < RegVectors) ? token_values[k] : p2_extra[k - RegVectors][p2_tid];
                            write_fp8_fp4_vec(StoreFP4 ? bexp_q[k] : 0u,
                                              StoreFP8 ? (fp8_dst + k * 256) : nullptr,
                                              StoreFP4 ? (fp4_dst + k * 128) : nullptr, v, inv_s);
                        }
                    }
                }
            } else {
                // S == 8: All 8 splits active with 2 warps/token (4 tokens/CTA, half=0 owns iters 0..9 + folded Sinkhorn-20,
                // half=1 owns iters 10..19), exchanging per-half amax via 32B smem.p2.amax[4][2].
                const int tok_local = p2_warp & 3;
                const int half = p2_warp >> 2;
                const int iter_base = half * 10;
                const int row0 = split * 4 + tok_local;
                const int t0 = p2_mb * M + row0;
                const bool valid0 = !TailRows || t0 < tokens;

                float v0 = 0.f;
                const float* p_tok0 = partials_grp + row0 * P26;
                if (half == 0) {
                    if (p2_lane < 26) {
                        #pragma unroll
                        for (int sp = 0; sp < 8; ++sp) {
                            v0 += __ldbl(p_tok0 + sp * M * P26 + p2_lane);
                        }
                    }
                } else {
                    if (p2_lane == 25) {
                        #pragma unroll
                        for (int sp = 0; sp < 8; ++sp) {
                            v0 += __ldbl(p_tok0 + sp * M * P26 + 25);
                        }
                    }
                }
                const float sq0 = (half == 0) ? __shfl_sync(0xffffffff, v0, 24) : 0.f;
                const float usq0 = __shfl_sync(0xffffffff, v0, 25);
                float norm_inv0 = rsqrtf(usq0 / float(H) + a.norm_eps);
                asm volatile("" : "+f"(norm_inv0));

                float c = (half == 0) ? mhc_sinkhorn_init_1tok(v0, sq0, p2_lane, t0, valid0, H, a) : 0.f;

                uint8_t* sf_tok_row = smem.p2.sf[tok_local];
                uint8_t* sf_half_ptr = &sf_tok_row[iter_base * 8 + (p2_lane >> 2)];
                const auto* u_row = u_grp + int64_t(row0) * H + iter_base * 256 + h_lane;
                auto* y_row = StoreBF16 ? (y_base + int64_t(valid0 ? t0 : (tokens - 1)) * H + iter_base * 256 + h_lane) : nullptr;
                uint8_t* fp4_row = StoreFP4 ? (y_fp4_base + int64_t(valid0 ? t0 : (tokens - 1)) * (H / 2) + iter_base * 128 + (h_lane >> 1)) : nullptr;
                uint4 in0 = __ldbl(reinterpret_cast<const uint4*>(u_row + 0 * 256));
                uint4 in1 = __ldbl(reinterpret_cast<const uint4*>(u_row + 1 * 256));
                uint4 in2 = __ldbl(reinterpret_cast<const uint4*>(u_row + 2 * 256));
                uint4 in3 = __ldbl(reinterpret_cast<const uint4*>(u_row + 3 * 256));
                float4 w0_p = *reinterpret_cast<const float4*>(w_ptr + iter_base * 256 + p2_lane * 4);
                float4 w1_p = *reinterpret_cast<const float4*>(w_ptr + iter_base * 256 + p2_lane * 4 + 128);
                uint32_t token_amax_u = 0u;

                #pragma unroll
                for (int k = 0; k < 10; ++k) {
                    const float4 w0 = w0_p, w1 = w1_p;
                    const uint4 input = ((k & 3) == 0) ? in0 : (((k & 3) == 1) ? in1 : (((k & 3) == 2) ? in2 : in3));
                    if (half == 0) {
                        if (k > 0) {
                            c = mhc_sinkhorn_row_norm(c, sink_eps);
                        }
                        {
                            c = mhc_sinkhorn_col_norm(c, sink_eps);
                        }
                    }
                    const uint4 output = mhc_rmsnorm_vec8(input, norm_inv0, w0, w1);
                    if constexpr (StoreBF16) {
                        if (valid0) tix::st_global_wt_v4(y_row + k * 256, output);
                    }
                    if (k + 1 < 10) {
                        const int w_base = (iter_base + k + 1) * 256 + p2_lane * 4;
                        w0_p = *reinterpret_cast<const float4*>(w_ptr + w_base);
                        w1_p = *reinterpret_cast<const float4*>(w_ptr + w_base + 128);
                    }
                    if (k + 4 < 10) {
                        uint4 nxt_in = __ldbl(reinterpret_cast<const uint4*>(u_row + (k + 4) * 256));
                        if ((k & 3) == 0) in0 = nxt_in;
                        else if ((k & 3) == 1) in1 = nxt_in;
                        else if ((k & 3) == 2) in2 = nxt_in;
                        else in3 = nxt_in;
                    }
                    if constexpr (NeedSecondPass) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        token_amax_u = max(token_amax_u, local_amax);
                        if constexpr (StoreFP4) {
                            const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                            if ((p2_lane & 3) == 0) sf_half_ptr[k * 8] = static_cast<uint8_t>(biased_exp);
                        }
                        if (k < RegVectors) token_values[k] = output;
                        else p2_extra[k - RegVectors][p2_tid] = output;
                    } else if constexpr (StoreFP4) {
                        const uint32_t local_amax = bf16x8_amax_u16(output);
                        const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
                        if ((p2_lane & 3) == 0) sf_half_ptr[k * 8] = static_cast<uint8_t>(biased_exp);
                        if (valid0) {
                            write_fp8_fp4_vec(biased_exp, nullptr, fp4_row + k * 128, output, 0.f);
                        }
                    }
                    if (half == 0) {
                        {
                            c = mhc_sinkhorn_row_norm(c, sink_eps);
                        }
                        {
                            c = mhc_sinkhorn_col_norm(c, sink_eps);
                        }
                    }
                }
                if (half == 0 && p2_lane < 16 && valid0) a.new_comb[int64_t(t0) * 16 + p2_lane] = c;
                if constexpr (StoreFP4) {
                    if (valid0) {
                        __syncwarp();
                        if (p2_lane < 20) {
                            uint32_t* sf_dst = a.y_fp4_sf + int64_t(t0) * (H / 128) + half * 20;
                            const uint32_t sf_word = *reinterpret_cast<const uint32_t*>(sf_tok_row + (half * 20 + p2_lane) * 4);
                            tix::st_global_cs_u32(sf_dst + p2_lane, sf_word);
                        }
                    }
                }
                if constexpr (NeedSecondPass) {
                    #pragma unroll
                    for (int shift = 1; shift < 32; shift <<= 1) {
                        token_amax_u = max(token_amax_u, __shfl_xor_sync(0xffffffff, token_amax_u, shift));
                    }
                    if (p2_lane == 0) smem.p2.amax[tok_local][half] = token_amax_u;
                    __ppu_barrier_sync_defer(0, 256, 1);
                    if (valid0) {
                        const uint32_t full_amax_u = max(smem.p2.amax[tok_local][0], smem.p2.amax[tok_local][1]);
                        float scale, inv_s;
                        compute_token_fp8_scale(DG_BF162FLOAT(DG_USHORT_AS_BF16(static_cast<uint16_t>(full_amax_u))), scale, inv_s);
                        if (half == 0 && p2_lane == 0) reinterpret_cast<float*>(a.primary_sf)[int64_t(t0) * a.sf_stride_token] = scale;
                        uint8_t* fp8_dst = StoreFP8 ? (y_fp8_base + int64_t(t0) * H + iter_base * 256 + h_lane) : nullptr;
                        uint8_t* fp4_dst = StoreFP4 ? (y_fp4_base + int64_t(t0) * (H / 2) + iter_base * 128 + (h_lane >> 1)) : nullptr;
                        uint32_t cur_be = 0u;
                        if constexpr (StoreFP4) cur_be = sf_half_ptr[0];
                        #pragma unroll
                        for (int k = 0; k < RegVectors; ++k) {
                            uint32_t nxt_be = 0u;
                            if constexpr (StoreFP4) nxt_be = sf_half_ptr[(k + 1) * 8];
                            write_fp8_fp4_vec(cur_be,
                                              StoreFP8 ? (fp8_dst + k * 256) : nullptr,
                                              StoreFP4 ? (fp4_dst + k * 128) : nullptr, token_values[k], inv_s);
                            cur_be = nxt_be;
                        }
                        uint4 cur_v = p2_extra[0][p2_tid];
                        #pragma unroll
                        for (int k = RegVectors; k < 10; ++k) {
                            uint4 nxt_v = cur_v;
                            uint32_t nxt_be = cur_be;
                            if (k + 1 < 10) {
                                nxt_v = p2_extra[k + 1 - RegVectors][p2_tid];
                                if constexpr (StoreFP4) nxt_be = sf_half_ptr[(k + 1) * 8];
                            }
                            write_fp8_fp4_vec(cur_be,
                                              StoreFP8 ? (fp8_dst + k * 256) : nullptr,
                                              StoreFP4 ? (fp4_dst + k * 128) : nullptr, cur_v, inv_s);
                            cur_v = nxt_v; cur_be = nxt_be;
                        }
                    }
                }
            }

            unsigned long long b2_tgt = 0ULL;
            const bool need_b2 = !IsOneWave && (wave_idx + 1 < loop_waves);
            if (need_b2) {
                __ppu_barrier_sync_defer(0, 256, 1);
                if (p2_tid == 0) {
                    auto* ptr = reinterpret_cast<unsigned long long*>(a.counters) + group_id;
                    const unsigned long long prev = atomicAdd(ptr, 1ULL);
                    b2_tgt = (prev / static_cast<unsigned long long>(S) + 1ULL) * static_cast<unsigned long long>(S);
                    if (prev + 1ULL == b2_tgt) b2_tgt = 0ULL;
                }
            }
            if constexpr (NeedSecondPass) {
                if (has_prev) {
                    uint32_t cur_be = 0u;
                    if constexpr (StoreFP4) cur_be = sf_ptr[0];
                    #pragma unroll
                    for (int iter = 0; iter < RegVectors; ++iter) {
                        uint32_t nxt_be = 0u;
                        if constexpr (StoreFP4) nxt_be = sf_ptr[(iter + 1) * 8];
                        write_fp8_fp4_vec(cur_be, prev_fp8_dst + iter * 256,
                                          StoreFP4 ? (prev_fp4_dst + iter * 128) : nullptr,
                                          token_values[iter], prev_inv);
                        cur_be = nxt_be;
                    }
                    uint4 cur_v = p2_extra[0][p2_tid];
                    #pragma unroll
                    for (int iter = RegVectors; iter < Iters; ++iter) {
                        uint4 nxt_v = cur_v;
                        uint32_t nxt_be = cur_be;
                        if (iter + 1 < Iters) {
                            nxt_v = p2_extra[iter + 1 - RegVectors][p2_tid];
                            if constexpr (StoreFP4) nxt_be = sf_ptr[(iter + 1) * 8];
                        }
                        write_fp8_fp4_vec(cur_be, prev_fp8_dst + iter * 256,
                                          StoreFP4 ? (prev_fp4_dst + iter * 128) : nullptr,
                                          cur_v, prev_inv);
                        cur_v = nxt_v; cur_be = nxt_be;
                    }
                }
            }
            if (need_b2) {
                if (p2_tid == 0 && b2_tgt != 0ULL) {
                    const volatile unsigned long long* vptr =
                        reinterpret_cast<const volatile unsigned long long*>(a.counters) + group_id;
                    #pragma unroll 1
                    while (*vptr < b2_tgt) { __nanosleep(2); }
                }
                __ppu_barrier_sync_defer(0, 256, 0);
            }
        } // end Phase 2
    } // end mb
#endif
}


} // namespace deep_gemm::mhc
