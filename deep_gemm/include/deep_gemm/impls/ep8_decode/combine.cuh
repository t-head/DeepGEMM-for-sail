#pragma once
#include <deep_gemm/impls/ep8_decode/dispatch.cuh>
namespace deep_gemm::ep8_decode {
struct ReturnContext {
    const int32_t *src_info;
    uint64_t peer_lane;
    uint32_t cap, mt, rank;
};
__device__ __forceinline__ ReturnContext load_return_context(const int64_t *spec) {
    ReturnContext c;
    c.src_info = reinterpret_cast<const int32_t *>(__ldg(spec + 8));
    const auto *ep = reinterpret_cast<const int32_t *>(__ldg(spec + 9));
    c.cap = uint32_t(__ldg(spec + 10));
    c.mt = uint32_t(__ldg(spec + 11));
    c.rank = uint32_t(__ldg(spec + 12));
    const uint64_t slot = uint64_t(uint32_t(__ldg(ep)) & 1u) * uint64_t(__ldg(spec + 13));
    c.peer_lane = uint64_t(__ldg(spec + (threadIdx.x & 7))) + slot;
    return c;
}
// Register transpose: lane groups initially own different rows and eight N
// pairs. Transpose the 8x8 pair matrix across the eight four-lane groups; each
// warp can then publish one contiguous 128-byte row with a native bulk store.
template <int BM, int BN, int Hidden, int Topk, class Acc, class MMA, class Context>
__device__ __forceinline__ void push_return_tile_warp(const Acc &accum, MMA mma, const Context &ctx,
                                                      uint32_t expert, uint32_t m_block, uint32_t n_block,
                                                      uint32_t valid_m) {
    using namespace cute;
    static_assert(BN == 64);
    CUTE_STATIC_ASSERT_V(size<2>(accum) * size<2>(shape<0>(accum)) == Int<8>{});
    auto id = make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{}));
    auto coords = mma.get_thread_slice(threadIdx.x).partition_C(id);
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t base = uint64_t(expert) * ctx.cap + m_block * BM;
    CUTLASS_PRAGMA_UNROLL
    for (int wm = 0; wm < size<1>(accum); ++wm) {
        CUTLASS_PRAGMA_UNROLL
        for (int mm = 0; mm < size<1>(shape<0>(accum)); ++mm) {
            auto rc = coords(make_coord(Int<0>{}, mm, Int<0>{}), wm, Int<0>{});
            uint32_t row = uint32_t(get<0>(rc)), packed = 0u;
            if (row < valid_m && (lane & 3u) == 0u)
                packed = uint32_t(__ldg(ctx.src_info + base + row));
            packed = __shfl_sync(0xffffffffu, packed, lane & ~3u);
            uint32_t dst = packed >> SourceRankShift;
            const uint64_t output_row = ((packed >> SourceTokenBits) & 15u) * ctx.mt + (packed & (FanOut - 1));
            uint64_t peer = uint64_t(__shfl_sync(0xffffffffu, uint32_t(ctx.peer_lane), dst)) |
                            (uint64_t(__shfl_sync(0xffffffffu, uint32_t(ctx.peer_lane >> 32), dst)) << 32);
            const uint64_t address = peer + (output_row * Hidden + n_block * BN) * 2u;
            uint32_t pairs[8];
            cute::for_each(cute::make_int_sequence<8>{}, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                auto v = accum(make_coord(_, mm, Int<C % 2>{}), wm, Int<C / 2>{});
                auto *bf = reinterpret_cast<__ppu_bfloat16 *>(&pairs[C]);
                bf[0] = __float2bfloat16_rn(float(v(0)));
                bf[1] = __float2bfloat16_rn(float(v(1)));
            });
            cute::for_each(cute::make_int_sequence<3>{}, [&](auto bb) {
                constexpr int Bit = 1 << decltype(bb)::value, Delta = Bit * 4;
                cute::for_each(cute::make_int_sequence<8>{}, [&](auto cc) {
                    constexpr int C = decltype(cc)::value;
                    if constexpr ((C & Bit) == 0) {
                        uint32_t partner =
                            __shfl_xor_sync(0xffffffffu, (lane & Delta) ? pairs[C] : pairs[C | Bit], Delta);
                        if (lane & Delta)
                            pairs[C] = partner;
                        else
                            pairs[C | Bit] = partner;
                    }
                });
            });
            cute::for_each(cute::make_int_sequence<8>{}, [&](auto rr) {
                constexpr int R = decltype(rr)::value;
                const uint32_t target_row = __shfl_sync(0xffffffffu, row, R * 4);
                const uint64_t out_address =
                    uint64_t(__shfl_sync(0xffffffffu, uint32_t(address), R * 4)) |
                    (uint64_t(__shfl_sync(0xffffffffu, uint32_t(address >> 32), R * 4)) << 32);
                const uint32_t target_rank = __shfl_sync(0xffffffffu, dst, R * 4);
                // The leader computed all eight results. Rebase the byte offset
                // from rank zero onto each destination, preserving the top-k slot.
                const uint32_t broadcast = __shfl_sync(0xffffffffu, packed, R * 4) & FanOut;
                if (__any_sync(0xffffffffu, target_row < valid_m && broadcast)) {
                    const uint64_t off =
                        out_address -
                        (uint64_t(__shfl_sync(0xffffffffu, uint32_t(ctx.peer_lane), 0)) |
                         (uint64_t(__shfl_sync(0xffffffffu, uint32_t(ctx.peer_lane >> 32), 0)) << 32));
#pragma unroll 1
                    for (unsigned d = 0; d < 8; ++d) {
                        const uint64_t ptr =
                            uint64_t(__shfl_sync(0xffffffffu, uint32_t(ctx.peer_lane), d)) |
                            (uint64_t(__shfl_sync(0xffffffffu, uint32_t(ctx.peer_lane >> 32), d)) << 32);
                        if (target_row >= valid_m || !broadcast)
                            continue;
                        if (d == ctx.rank)
                            __ppu_global_store_bulk_volatile_b32((volatile void *)(ptr + off), pairs[R]);
                        else
                            __ppu_remote_store_bulk_volatile_b32((volatile void *)(ptr + off), pairs[R]);
                    }
                }
                if (!broadcast && target_row < valid_m) {
                    if (target_rank == ctx.rank)
                        __ppu_global_store_bulk_volatile_b32((volatile void *)out_address, pairs[R]);
                    else
                        __ppu_remote_store_bulk_volatile_b32((volatile void *)out_address, pairs[R]);
                }
            });
        }
    }
}

__device__ __forceinline__ uint32_t acquire_flag(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void release_flag(uint32_t *p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
template <int K>
__device__ void prefix_reduce(uint8_t *buf, const int64_t *peers, const int *ep, int rank, const int64_t *ids,
                              const float *weights, __ppu_bfloat16 *out) {
    constexpr int H = K == 8 ? 6144 : K == 6 ? 4096 : 2560, T = 128;
    constexpr int Warps = K == 8 ? 12 : 4, First = K == 8 ? 2 : 0;
    constexpr int Segments = (H + Warps * 256 - 1) / (Warps * 256);
    constexpr int Experts = K == 10 ? 512 : 256;
    constexpr uint64_t B = uint64_t(K) * T * H * 2;
    int tid = threadIdx.x, warp = tid / 32;
    int tok = blockIdx.x / Segments, col = (blockIdx.x % Segments * Warps + warp) * 256;
    unsigned epoch = *ep;
    if (blockIdx.x == 0 && tid < 8)
        deep_gemm::ep8_decode::release_flag(reinterpret_cast<uint32_t *>(peers[tid] + B * 2 + rank * 128),
                                            epoch);
    auto wait = [&](int owner) {
        auto *f = reinterpret_cast<const unsigned *>(buf + 2 * B + owner * 128);
        auto t = clock64();
        while (int32_t(deep_gemm::ep8_decode::acquire_flag(f) - epoch) < 0) {
            if (clock64() - t > 6000000000ull)
                asm("trap;");
        }
    };
    float sum[8] = {};
    auto consume = [&](int k) {
        int ex = ids[tok * K + k];
        if (unsigned(ex) < Experts) {
            const auto *row =
                reinterpret_cast<const __ppu_bfloat16 *>(buf + B * (epoch & 1)) + (k * T + tok) * H + col;
            uint4 packed = __ppu_global_load_bulk_volatile_b32x4(row);
            const auto *x = reinterpret_cast<const __ppu_bfloat16 *>(&packed);
            float w = weights[tok * K + k];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                sum[i] = fmaf(__bfloat162float(x[i]), w, sum[i]);
        }
    };
    if constexpr (First) {
        if (tid < First) {
            int ex = ids[tok * K + tid];
            if (unsigned(ex) < Experts)
                wait(ex / (Experts / 8));
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < First; ++k)
            consume(k);
    }
    if (tid < 8)
        wait(tid);
    __syncthreads();
    if (col >= H)
        return;
#pragma unroll
    for (int k = First; k < K; ++k)
        consume(k);
    uint4 result;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        reinterpret_cast<__ppu_bfloat16 *>(&result)[i] = __float2bfloat16_rn(sum[i]);
    __ppu_global_store_bulk_volatile_b32x4(out + tok * H + col, result);
}

} // namespace deep_gemm::ep8_decode
