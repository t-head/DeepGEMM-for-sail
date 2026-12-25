// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/mma/ppu0015_fp4_mma.cuh>
#include <deep_gemm/scheduler/ppu0015_mega_moe_fp4_tiles.cuh>

namespace deep_gemm {

// Two independent A descriptors share the same staged B and SFB. Using a
// second fragment keeps both scale iterators within the four-group limit.
template <class Body, class Extra, int columns, int packed, int k_depth, int depth>
struct Fp4L1PanelPair {
    static constexpr int base_rows = sched::Fp4L1Rows::kCompact;
    CUTLASS_HOST_DEVICE static constexpr int phase(int k) { return k % depth; }
    CUTLASS_HOST_DEVICE static constexpr int prefetch(int k) { return k + depth - 1; }
    using Mainloop = typename Body::Mainloop;
    using Additional = typename Extra::Mainloop;
    static_assert(packed % k_depth == 0 && depth >= 2);
    static_assert(Body::WarpOnM::value == Extra::WarpOnM::value);
    static_assert(Body::WarpOnN::value == Extra::WarpOnN::value);
    static_assert(std::is_same_v<typename Mainloop::SmemLayoutB, typename Additional::SmemLayoutB>);
    static_assert(std::is_same_v<typename Mainloop::SmemLayoutSFB, typename Additional::SmemLayoutSFB>);
    static_assert(Mainloop::AIU_SFA_WARP == 2 && Additional::AIU_SFA_WARP == 2);
    static_assert(Mainloop::AIU_SFB_WARP == 3);
    struct alignas(128) Pages {
        typename Mainloop::SharedStorage common;
        alignas(128) decltype(Additional::SharedStorage::smem_a) extra;
        alignas(128) decltype(Additional::SharedStorage::smem_sfa) extra_sf;
    };

    // One producer warp per data kind. Only the A and SFA producers
    // issue a second transfer, on the same warp that waited for the data.
    template <class Op, class Global, class Shared>
    CUTLASS_DEVICE static void issue(Op& op, const Global& from, Shared& to, int k, int slot) {
        using namespace cute;
        auto thread = op.get_slice(threadIdx.x);
        auto src = thread.partition_S(from);
        auto dst = thread.partition_D(to);
        copy(op, src(_, _, _, k), dst(_, _, _, slot));
    }

    template <class L, class Scale, class Fragments>
    CUTLASS_DEVICE static int offset(Scale& scale, Fragments& f, int axis) {
        using namespace cute;
        constexpr int count = decltype(size<1>(f))::value;
        using Pitch = std::remove_cv_t<std::remove_reference_t<decltype(stride<1>(f))>>;
        constexpr auto pitch = [](auto layout) constexpr {
            if constexpr (cute::is_scaled_basis<decltype(layout)>::value)
                return layout.value();
            else
                return layout;
        }(Pitch{});
        static_assert(count >= 1 && count <= 4);
        int start = 0;
        L::cal_ldmat_offset(start, scale, threadIdx.x % 32, axis, Int<count>{}, Int<pitch>{});
        return start;
    }

    // Reuse B from shared memory for the two MMA partitions. Preserve K
    // order within both output fragments and do not reassociate partials.
    template <class P, class SA, class SB, class SFA, class SFB, class Frag>
    CUTLASS_DEVICE static void accumulate(SA a, SB b, SFA sa, SFB sb, Frag& result, int page) {
        using namespace cute;
        using L = typename P::Mainloop;
        typename P::Mma op;
        const int warp = threadIdx.x / 32;
        auto worker = op.get_thread_slice(threadIdx.x);
        auto ra = worker.partition_fragment_A(a(_, _, 0));
        auto rb = worker.partition_fragment_B(b(_, _, 0));
        auto ca = make_tiled_copy_A(typename L::SmemCopyAtomA{}, op);
        auto cb = make_tiled_copy_B(typename L::SmemCopyAtomB{}, op);
        ca.smem_base_ = raw_pointer_cast(a.data());
        cb.smem_base_ = raw_pointer_cast(b.data());
        auto ta = ca.get_thread_slice(warp * 32);
        auto tb = cb.get_thread_slice(warp * 32);
        auto from_a = ta.partition_S(make_mix_tensor_like(a));
        auto from_b = tb.partition_S(make_mix_tensor_like(b));
        auto to_a = ta.retile_D(ra);
        auto to_b = tb.retile_D(rb);
        constexpr int atoms = k_depth / 32;
        static_assert(decltype(size<2>(ra))::value == atoms &&
                      decltype(size<2>(rb))::value == atoms);
        auto rsa = make_tensor<uint32_t>(Shape<_1, _1, Int<atoms>>{});
        auto rsb = make_tensor<uint32_t>(Shape<_1, _1, Int<atoms>>{});
        typename L::SmemLayoutSFA la{};
        typename L::SmemLayoutSFB lb{};
        const int lanes_a = offset<L>(la, from_a, warp % L::warp_on_m);
        const int lanes_b = offset<L>(lb, from_b, warp / L::warp_on_m);
        auto read = [&](auto k) {
            copy(ca, from_a(_, _, k, page), to_a(_, _, k));
            copy(cb, from_b(_, _, k, page), to_b(_, _, k));
            L::sf_s2r(sa, rsa, lanes_a, threadIdx.x % 32, k, page);
            L::sf_s2r(sb, rsb, lanes_b, threadIdx.x % 32, k, page);
        };
        read(_0{});
        for_each(make_int_sequence<atoms>{}, [&](auto k) {
            if constexpr (decltype(k)::value + 1 < atoms)
                read(Int<decltype(k)::value + 1>{});
            cute::transform(ra(_, _, k), typename L::TransformA{});
            cute::transform(rb(_, _, k), typename L::TransformB{});
            cute::gemm(op, result, ra(_, _, k), rsa(_, _, k), rb(_, _, k), rsb(_, _, k), result);
        });
    }

    template <class Problem, class Position, class C, class D>
    CUTLASS_DEVICE static void multiply(const typename Mainloop::Params& p, const Problem& dims,
                                        const Position& pos, C& head, D& tail, char* scratch) {
        using namespace cute;
        // Wait for the two independent copy tickets before reusing B. The
        // scale partitions cover the whole expert, including both tickets.
        const unsigned lane = threadIdx.x % 32;
        const unsigned producer = threadIdx.x / 32;
        if (producer == 0) {
            if (lane < 2) comm::wait_copy_stripe(p.copy_ready_flags + lane, p.generation, 1);
            __syncwarp();
        }
        if (producer == Mainloop::AIU_SFA_WARP) {
            using LayoutSF = FusedSfaPartitionLayout;
            constexpr unsigned blocks = Mainloop::SfaScaleBlocks;
            static_assert(LayoutSF::kNumPartitions <= 32);
            if (lane < LayoutSF::kNumPartitions && LayoutSF::partition_begin_scale_block(blocks, lane) < blocks) {
                while (tix::ld_ready_flag_uncached(p.sfa_ready_flags + lane) != p.generation) {}
            }
            __syncwarp();
        }
        // Reuse the same warps with a second A descriptor and the shared B tile.
        const int live = get<0>(dims) - base_rows;
        const Problem tail_dims{live, columns, packed, 1};
        typename Additional::Params x{};
        x.problem_shape = {live, columns, packed};
        x.ptr_A = p.ptr_A + int64_t(base_rows) * packed;
        x.ptr_scale_A = p.ptr_scale_A + base_rows;
        x.ptr_B = p.ptr_B;
        x.ptr_scale_B = p.ptr_scale_B;
        x.dA = p.dA;
        x.dB = p.dB;
        x.dSFA = p.dSFA;
        x.dSFB = p.dSFB;
        Mainloop full(p, dims);
        Additional short_rows(x, tail_dims);
        auto big = full.load_init(dims, pos, p);
        auto small = short_rows.load_init(tail_dims, pos, x);
        auto& storage = *reinterpret_cast<Pages*>(scratch);
        auto a = make_tensor(make_smem_ptr(storage.common.smem_a.data()), typename Mainloop::SmemLayoutA{});
        auto b = make_tensor(make_smem_ptr(storage.common.smem_b.data()), typename Mainloop::SmemLayoutB{});
        auto sa =
            make_tensor(make_smem_ptr(storage.common.smem_sfa.data()), typename Mainloop::SmemLayoutSFA{});
        auto sb =
            make_tensor(make_smem_ptr(storage.common.smem_sfb.data()), typename Mainloop::SmemLayoutSFB{});
        auto e = make_tensor(make_smem_ptr(storage.extra.data()), typename Additional::SmemLayoutA{});
        auto se = make_tensor(make_smem_ptr(storage.extra_sf.data()), typename Additional::SmemLayoutSFA{});
        const int warp = threadIdx.x / 32;
        constexpr int count = packed / k_depth;
        auto load = [&](int k) {
            if (k < count) {
                const int slot = phase(k);
                if (warp == 0) {
                    issue(full.gmem_tiled_copy_A, get<0>(big), a, k, slot);
                    issue(short_rows.gmem_tiled_copy_A, get<0>(small), e, k, slot);
                } else if (warp == 1) {
                    issue(full.gmem_tiled_copy_B, get<1>(big), b, k, slot);
                } else if (warp == 2) {
                    issue(full.gmem_tiled_copy_SFA, get<2>(big), sa, k, slot);
                    issue(short_rows.gmem_tiled_copy_SFA, get<2>(small), se, k, slot);
                } else if (warp == 3) {
                    issue(full.gmem_tiled_copy_SFB, get<3>(big), sb, k, slot);
                }
            }
            // Commit an empty group on drain to keep the wait distance fixed.
            cp_async_fence();
        };
        clear(head);
        clear(tail);
#pragma unroll
        for (int k = 0; k < depth - 1; ++k) load(k);
        // The following barrier retires the prior use of the free page.
#pragma unroll 1
        for (int k = 0; k < count; ++k) {
            cp_async_wait<depth - 2>();
            __syncthreads();
            load(prefetch(k));
            accumulate<Body>(a, b, sa, sb, head, phase(k));
            accumulate<Extra>(e, b, se, sb, tail, phase(k));
        }
        cp_async_wait<0>();
        __syncthreads();
    }
};

}  // namespace deep_gemm
