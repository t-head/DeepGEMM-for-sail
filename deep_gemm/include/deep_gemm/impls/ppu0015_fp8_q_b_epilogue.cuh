#pragma once

#include <deep_gemm/common/api_builtin.cuh>
#include <deep_gemm/impls/ppu0015_int8_densegemm_cutlass3.cuh>

namespace deep_gemm::q_b_detail {
using namespace cute;

// The input weight rows use this permutation of the already projected Q layout.
// Within N256, [wn2,warpN2,mn1,lanePair2,byte1] maps to
// [warpN2,lanePair2,wn2,mn1,byte1]. Adjacent pairs remain adjacent.
CUTLASS_HOST_DEVICE constexpr int projected_column(int column) {
    return (column & ~255) | ((column & 0x30) << 2) | ((column & 6) << 3) |
           ((column & 0xc0) >> 4) | ((column & 8) >> 2) | (column & 1);
}

CUTLASS_DEVICE float2 round_bf16(float a, float b) {
#if defined(DG_Q_B_PREFILL)
    // Packing zero into the low lane leaves the rounded BF16 in the
    // high half of an FP32 word, avoiding a shift and mask per pair.
    auto round_one = [](float x) {
        auto pair = DG_FLOATS2BF162_RN(0.f, x);
        float out;
        __builtin_memcpy(&out, &pair, sizeof(out));
        return out;
    };
    return {round_one(a), round_one(b)};
#else
    return DG_BF1622FLOAT2(DG_FLOATS2BF162_RN(a, b));
#endif
}

CUTLASS_DEVICE float2 rotate_bf16(float a, float b, float cs, float sn) {
    return round_bf16(fmaf(a, cs, -b * sn), fmaf(a, sn, b * cs));
}

CUTLASS_DEVICE float2 rotate_bf16(float a, float b, const float* rope, int pair) {
    return rotate_bf16(a, b, rope[pair], rope[32 + pair]);
}

CUTLASS_DEVICE uint32_t pack_four(float a, float b, float c, float d) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    int high = __ppu_f322e4m3_rtte(c, d, 0, 0);
    return __ppu_f322e4m3_rtte(a, b, high, 0);
#else
    cutlass::Array<float, 4> values;
    values[0] = a; values[1] = b; values[2] = c; values[3] = d;
    auto q = cutlass::NumericArrayConverter<cutlass::float_e4m3_t, float, 4>{}(values);
    return *reinterpret_cast<uint32_t*>(q.data());
#endif
}

template<bool NativeQ8, bool PacketStore, int BlockM, int BlockN, bool SplitIndex = false,
         bool FullRows = false, bool VectorRope = false, int PrefetchCols = 0, bool Projected = false>
class Epilogue {
public:
#if defined(DG_Q_B_PREFILL)
    static constexpr bool kPrefillQ8 = DG_Q_B_PREFILL_Q8;
    static constexpr bool kMaskedPrefill = DG_Q_B_MASKED_Q8;
#else
    static constexpr bool kPrefillQ8 = false;
    static constexpr bool kMaskedPrefill = false;
#endif
    static_assert(!SplitIndex || 32768 % BlockN == 0);
    static constexpr bool kNativeQ8 = NativeQ8;
    static constexpr bool kSplitIndex = SplitIndex;
    static constexpr bool kFullRows = FullRows;
    static constexpr bool kVectorRope = VectorRope;
    static constexpr int kPrefetchCols = PrefetchCols;
    static constexpr bool kSingleTile = PrefetchCols != 0;
    static constexpr bool kProjected = Projected;
    static_assert(!Projected || (NativeQ8 && !PacketStore));
    using ElementC = cutlass::bfloat16_t;
    using ElementD = cute::conditional_t<NativeQ8, cutlass::float_e4m3_t, cutlass::bfloat16_t>;
    using ElementCompute = float;
    using StrideC = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideD = StrideC;
    struct SharedStorage {};
    struct Arguments {
        ElementC const* ptr_C;
        StrideC dC;
        ElementD* ptr_D;
        StrideD dD;
        int32_t const* positions;
        float const* angles;
        cutlass::bfloat16_t* ptr_index;
    };
    using Params = Arguments;

    CUTLASS_DEVICE Epilogue(Params const& params, SharedStorage const&) : p(params) {}

    template<class Problem, class Block, class Coord, class Engine, class Layout,
             class Mma, class Residue>
    CUTLASS_DEVICE void operator()(Problem problem, Block shape, Coord block,
        Tensor<Engine, Layout> const& accum, Mma mma, Residue residue, int tid, char*) {
        if constexpr (SplitIndex) {
            if (get<1>(block) * BlockN >= 32768) {
                store_index(shape, block, accum, mma, residue, tid);
                return;
            }
        }
        if constexpr (PacketStore) {
            static_assert(BlockN == 256, "Q_B packet store requires N256");
            // The masked prefill variant only needs row checks on the final M tile.
            const bool full_tile = kMaskedPrefill && BlockM == 256 && get<0>(residue) >= BlockM;
            if (NativeQ8 && get<1>(block) * BlockN >= 28672) {
                if (full_tile)
                    return packet<true, true>(problem, shape, block, accum, mma, residue, tid);
                packet<true>(problem, shape, block, accum, mma, residue, tid);
            } else {
                if (full_tile)
                    return packet<false, true>(problem, shape, block, accum, mma, residue, tid);
                packet<false>(problem, shape, block, accum, mma, residue, tid);
            }
        } else {
            scatter(problem, shape, block, accum, mma, residue, tid);
        }
    }

private:
    Params p;

    template<class Block, class Coord, class Engine, class Layout, class Mma, class Residue>
    CUTLASS_DEVICE void store_index(Block block_shape, Coord block,
        Tensor<Engine, Layout> const& accum, Mma mma, Residue residue, int tid) {
        auto coordinates = make_identity_tensor(take<0, 2>(block_shape));
        auto c = mma.get_thread_slice(tid).partition_C(coordinates);
        auto [bm, bn, bk, bl] = block;
        CUTLASS_PRAGMA_UNROLL
        for (int wm = 0; wm < size<1>(c); ++wm) {
            CUTLASS_PRAGMA_UNROLL
            for (int mm = 0; mm < size<1>(shape<0>(c)); ++mm) {
                const int local_row = get<0>(c(make_coord(Int<0>{}, mm, Int<0>{}), wm, Int<0>{}));
                if (local_row >= get<0>(residue)) continue;
                auto* row = p.ptr_index + int64_t(local_row + bm * BlockM) * 4096 + bn * BlockN - 32768;
                CUTLASS_PRAGMA_UNROLL
                for (int wn = 0; wn < size<2>(c); ++wn) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int nn = 0; nn < size<2>(shape<0>(c)); ++nn) {
                        const auto pair = make_coord(Int<0>{}, mm, nn);
                        const int col = get<1>(c(pair, wm, wn));
                        if (col >= get<1>(residue)) continue;
                        auto values = *reinterpret_cast<const cutlass::Array<float, 2>*>(
                            accum(make_coord(_, mm, nn), wm, wn).data());
                        auto bf16 = cutlass::NumericArrayConverter<cutlass::bfloat16_t, float, 2>{}(values);
                        *reinterpret_cast<uint32_t*>(row + col) = *reinterpret_cast<uint32_t*>(bf16.data());
                    }
                }
            }
        }
    }

    template<bool Rope, bool AllRows = FullRows, class Problem, class Block, class Coord, class Engine,
             class Layout, class Mma, class Residue>
    CUTLASS_DEVICE void packet(Problem problem, Block block_shape, Coord block,
        Tensor<Engine, Layout> const& accum, Mma mma, Residue residue, int tid) {
        auto coordinates = make_identity_tensor(take<0, 2>(block_shape));
        auto c = mma.get_thread_slice(tid).partition_C(coordinates);
        static_assert(size<2>(c) == 4 && size<2>(shape<0>(c)) == 2,
                      "Q_B packet weight layout requires WN64 with four N fragments");
        auto [bm, bn, bk, bl] = block;
        // The masked 256-row specialization has 129..255 live rows on its final tile.
        // Each M fragment spans 64 rows, so the first two are always valid.
        // Split tiles use a smaller BlockM and still check every row.
        const auto valid_row = [&](int wm, int row) {
            return AllRows || (kMaskedPrefill && BlockM == 256 && wm < 2) || row < get<0>(residue);
        };
        // The first row of every scheduled tile is valid. Masked lanes can
        // read that position early, but never store an out-of-range packet.
        constexpr bool preload_positions = FullRows || (VectorRope && !kSingleTile);
        int32_t positions[size<1>(c)][size<1>(shape<0>(c))];
        if constexpr (Rope && preload_positions) {
            CUTLASS_PRAGMA_UNROLL
            for (int wm = 0; wm < size<1>(c); ++wm) {
                CUTLASS_PRAGMA_UNROLL
                for (int mm = 0; mm < size<1>(shape<0>(c)); ++mm) {
                    int r = get<0>(c(make_coord(Int<0>{}, mm, Int<0>{}), wm, Int<0>{}));
                    positions[wm][mm] = p.positions[bm * BlockM + (valid_row(wm, r) ? r : 0)];
                }
            }
        }
        // For complete RoPE tiles, keep the first packet of each M fragment
        // until the second is ready. This overlaps table reads with stores.
        constexpr bool defer_stores = kPrefillQ8 && Rope && AllRows;
        constexpr int fragments = size<1>(c);
        uint4 pending[fragments];
        uint4* target[fragments];
#if defined(DG_Q_B_PREFILL)
        // Walk all warp fragments for each row within the MMA atom.
        CUTLASS_PRAGMA_UNROLL
        for (int mm = 0; mm < size<1>(shape<0>(c)); ++mm) {
            CUTLASS_PRAGMA_UNROLL
            for (int wm = 0; wm < size<1>(c); ++wm) {
#else
        CUTLASS_PRAGMA_UNROLL
        for (int wm = 0; wm < size<1>(c); ++wm) {
            CUTLASS_PRAGMA_UNROLL
            for (int mm = 0; mm < size<1>(shape<0>(c)); ++mm) {
#endif
                int local_row = get<0>(c(make_coord(Int<0>{}, mm, Int<0>{}), wm, Int<0>{}));
                if (valid_row(wm, local_row)) {
                    int row = local_row + bm * BlockM;
                    const int local_col = get<1>(c(make_coord(Int<0>{}, mm, Int<0>{}), wm, Int<0>{}));
                    const int column = kPrefillQ8 ? projected_column(local_col) + bn * BlockN
                                                  : projected_column(local_col + bn * BlockN);
                    uint4 q8, bf16_low, bf16_high;
                    float4 cosines[2], sines[2];
                    if constexpr (Rope && VectorRope) {
                        // Each 16-byte packet uses eight aligned, consecutive pairs.
                        const int pos = preload_positions ? positions[wm][mm] : p.positions[row];
                        const auto* angles = p.angles + int64_t(pos) * 64;
                        const int first = ((column / 1024) * 16 - 448) / 2;
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const auto* cs = reinterpret_cast<const float4*>(angles + first + 4 * i);
                            const auto* sn = reinterpret_cast<const float4*>(angles + first + 4 * i + 32);
                            // Only the masked FP8 store path also uses a read-only sine load.
                            cosines[i] = kPrefillQ8 ? __ldg(cs) : *cs;
                            sines[i] = kMaskedPrefill && !AllRows ? __ldg(sn) : *sn;
                        }
                    }
                    CUTLASS_PRAGMA_UNROLL
                    for (int f = 0; f < 4; ++f) {
                        const int wn = kPrefillQ8 ? 3 - f : f;
                        auto in0 = *reinterpret_cast<cutlass::Array<float, 2> const*>(
                            accum(make_coord(_, mm, Int<0>{}), wm, wn).data());
                        auto in1 = *reinterpret_cast<cutlass::Array<float, 2> const*>(
                            accum(make_coord(_, mm, Int<1>{}), wm, wn).data());
                        // Preserve the original GEMM BF16 rounding before either output mode.
                        auto bf0 = cutlass::NumericArrayConverter<cutlass::bfloat16_t, float, 2>{}(in0);
                        auto bf1 = cutlass::NumericArrayConverter<cutlass::bfloat16_t, float, 2>{}(in1);
                        if constexpr (!NativeQ8) {
                            auto* words = reinterpret_cast<uint32_t*>(wn < 2 ? &bf16_low : &bf16_high);
                            words[(wn & 1) * 2] = *reinterpret_cast<uint32_t*>(bf0.data());
                            words[(wn & 1) * 2 + 1] = *reinterpret_cast<uint32_t*>(bf1.data());
                        } else {
#if defined(DG_Q_B_PREFILL)
                            auto a = round_bf16(in0[0], in0[1]);
                            auto b = round_bf16(in1[0], in1[1]);
#else
                            float2 a{float(bf0[0]), float(bf0[1])};
                            float2 b{float(bf1[0]), float(bf1[1])};
#endif
                            if constexpr (Rope && VectorRope) {
                                const auto cs = cosines[wn / 2], sn = sines[wn / 2];
                                a = rotate_bf16(a.x, a.y, wn & 1 ? cs.z : cs.x, wn & 1 ? sn.z : sn.x);
                                b = rotate_bf16(b.x, b.y, wn & 1 ? cs.w : cs.y, wn & 1 ? sn.w : sn.y);
                            } else if constexpr (Rope) {
                                int pos = FullRows ? positions[wm][mm] : p.positions[row];
                                auto rope = p.angles + int64_t(pos) * 64;
                                int pair = ((column / 1024) * 16 - 448) / 2 + wn * 2;
                                a = rotate_bf16(a.x, a.y, rope, pair);
                                b = rotate_bf16(b.x, b.y, rope, pair + 1);
                            }
                            reinterpret_cast<uint32_t*>(&q8)[wn] = pack_four(a.x, a.y, b.x, b.y);
                        }
                    }
                    auto output = reinterpret_cast<uint4*>(p.ptr_D + int64_t(row) * 32768 + column);
                    if constexpr (NativeQ8) {
                        if constexpr (defer_stores) {
                            if (mm) *target[wm] = pending[wm];
                            target[wm] = output;
                            pending[wm] = q8;
                        } else {
                            output[0] = q8;
                        }
                    } else {
                        output[0] = bf16_low;
                        output[1] = bf16_high;
                    }
                }
            }
        }
        if constexpr (defer_stores) {
            CUTLASS_PRAGMA_UNROLL
            for (int wm = 0; wm < fragments; ++wm)
                *target[wm] = pending[wm];
        }
    }

    // Preserve the ordinary small-M mainloop and heuristic. The physical input
    // N tile may cut a packet, so predicate before translating its global column.
    template<class Problem, class Block, class Coord, class Engine, class Layout,
             class Mma, class Residue>
    CUTLASS_DEVICE void scatter(Problem, Block block_shape, Coord block,
        Tensor<Engine, Layout> const& accum, Mma mma, Residue residue, int tid) {
        auto coordinates = make_identity_tensor(take<0, 2>(block_shape));
        auto c = mma.get_thread_slice(tid).partition_C(coordinates);
        auto [bm, bn, bk, bl] = block;
        static_assert(BlockN % 16 == 0 && size<2>(shape<0>(c)) == 2,
                      "Q_B pair fusion requires whole N16 MMA boundaries");
        CUTLASS_PRAGMA_UNROLL
        for (int wm = 0; wm < size<1>(c); ++wm) {
            CUTLASS_PRAGMA_UNROLL
            for (int mm = 0; mm < size<1>(shape<0>(c)); ++mm) {
                int local_row = get<0>(c(make_coord(Int<0>{}, mm, Int<0>{}), wm, Int<0>{}));
                if (local_row >= get<0>(residue)) continue;
                int row = local_row + bm * BlockM;
                CUTLASS_PRAGMA_UNROLL
                for (int wn = 0; wn < size<2>(c); ++wn) {
                        auto coord = c(make_coord(Int<0>{}, mm, Int<0>{}), wm, wn);
                        if (get<1>(coord) < get<1>(residue)) {
                            // Both N pairs fit because N and every tile boundary
                            // are multiples of16. f(c+8)=f(c)+2 joins four values.
                            const int physical = get<1>(coord) + bn * BlockN;
                            int column = Projected ? physical : projected_column(physical);
                            auto in0 = *reinterpret_cast<cutlass::Array<float, 2> const*>(
                                accum(make_coord(_, mm, Int<0>{}), wm, wn).data());
                            auto in1 = *reinterpret_cast<cutlass::Array<float, 2> const*>(
                                accum(make_coord(_, mm, Int<1>{}), wm, wn).data());
                            auto bf0 = cutlass::NumericArrayConverter<cutlass::bfloat16_t, float, 2>{}(in0);
                            auto bf1 = cutlass::NumericArrayConverter<cutlass::bfloat16_t, float, 2>{}(in1);
                            auto output = p.ptr_D + int64_t(row) * 32768 + column;
                            if constexpr (NativeQ8) {
                                float2 a{float(bf0[0]), float(bf0[1])};
                                float2 b{float(bf1[0]), float(bf1[1])};
                                int dim = (column / 1024) * 16 + column % 16;
                                if (dim >= 448) {
                                    auto rope = p.angles + int64_t(p.positions[row]) * 64;
                                    a = rotate_bf16(a.x, a.y, rope, (dim - 448) / 2);
                                    b = rotate_bf16(b.x, b.y, rope, (dim - 448) / 2 + (Projected ? 4 : 1));
                                }
                                const auto bits = pack_four(a.x, a.y, b.x, b.y);
                                if constexpr (Projected) {
                                    // The two MMA pairs are eight columns apart in projected order.
                                    *reinterpret_cast<uint16_t*>(output) = uint16_t(bits);
                                    *reinterpret_cast<uint16_t*>(output + 8) = uint16_t(bits >> 16);
                                } else {
                                    *reinterpret_cast<uint32_t*>(output) = bits;
                                }
                            } else {
                                uint2 words{*reinterpret_cast<uint32_t*>(bf0.data()),
                                            *reinterpret_cast<uint32_t*>(bf1.data())};
                                *reinterpret_cast<uint2*>(output) = words;
                            }
                        }
                }
            }
        }
    }
};
} // namespace deep_gemm::q_b_detail
