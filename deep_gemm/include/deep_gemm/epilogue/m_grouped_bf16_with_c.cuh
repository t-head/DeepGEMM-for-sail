#pragma once

#include <type_traits>

#include <cutlass/epilogue/collective/default_epilogue.hpp>
#include <cutlass/arch/memory_ppu.h>
#include <cutlass/numeric_conversion.h>
#include <deep_gemm/cute_free/arch/ppu_tc02_copy.cuh>

namespace deep_gemm {

// Place successive 16-wide MMA atoms of one warp next to each other.
template <int Block, int Warps>
using GroupedBf16WarpAxis = cute::Layout<cute::Shape<cute::_16, cute::Int<Warps>, cute::Int<Block / (16 * Warps)>>,
                                        cute::Stride<cute::_1, cute::Int<Block / Warps>, cute::_16>>;

// The existing collective lays out [all A slots][all B slots]. Map a compact
// C prefix through retired slots, skipping the last live A and B. Excess C
// is read from global memory by the epilogue, so the A/B ring is never enlarged.
template <int BM, int BN, int BK, int Stages, int ShapeK>
struct GroupedBf16CStage {
    using Element = cutlass::bfloat16_t;
    static constexpr int a_slot = BM * BK;
    static constexpr int b_slot = BN * BK;
    static constexpr int retired_a = (Stages - 1) * a_slot;
    static constexpr int retired_b = (Stages - 1) * b_slot;
    static constexpr int staged = BM * BN < retired_a + retired_b ? BM * BN : retired_a + retired_b;
    static constexpr int last_slot = ((ShapeK - 1) / BK) % Stages;

    static constexpr bool more_k_tiles_than_stages = (ShapeK - 1) / BK + 1 > Stages;
    static constexpr bool fully_staged = staged == BM * BN;

    // Interleave atoms for mixed-source C so more register pairs map statically
    // to shared or global memory. Fully staged C groups adjacent output atoms.
    template <int WarpsM, int WarpsN>
    using MmaTile = cute::conditional_t<fully_staged,
        cute::Tile<GroupedBf16WarpAxis<BM, WarpsM>, GroupedBf16WarpAxis<BN, WarpsN>, cute::Underscore>,
        cute::Tile<cute::Int<WarpsM * 16>, cute::Int<WarpsN * 16>, cute::_16>>;

    CUTLASS_HOST_DEVICE static constexpr int physical(int logical) {
        return logical + (logical >= last_slot * a_slot ? a_slot : 0) +
                         (logical >= retired_a + last_slot * b_slot ? b_slot : 0);
    }

    // AIU writes one 128-byte-wide swizzled strip at a time. Choose a strip
    // height that divides both operand slots so a transfer never spans a hole.
    static constexpr int gcd(int a, int b) { return b ? gcd(b, a % b) : a; }
    static constexpr int width = 64;
    static constexpr bool bulk = BN % width == 0;
    static constexpr int rows = gcd(BM, gcd(a_slot, b_slot) / width);

    // In BF16 elements: the strip's start for bulk copies, or the element's
    // linear offset for row-major copies. Both exclude the live A/B slots.
    CUTLASS_HOST_DEVICE static constexpr int logical(int row, int col) {
        if constexpr (bulk)
            return (col / width) * BM * width + (row / rows) * rows * width;
        else
            return row * BN + col;
    }

    // An AIU strip resets the swizzle, but need not introduce a hole in
    // physical memory. Test whether every warp tile stays in one retired
    // span. Strip heights divisible by eight preserve the row XOR.
    template <int WarpRows, int WarpCols>
    CUTLASS_HOST_DEVICE static constexpr bool contiguous_span() {
        if (!fully_staged || !bulk || width % WarpCols != 0 || rows % 8 != 0) return false;
        for (int col = 0; col < BN; col += width) {
            for (int row = 0; row < BM; row += WarpRows) {
                const int first = logical(row, col);
                const int last = logical(row + WarpRows - 1, col);
                if (physical(last) - last != physical(first) - first) return false;
            }
        }
        return true;
    }

    template <int DR, int DC, int MaxLaneRow, int MaxLaneCol>
    CUTLASS_DEVICE static int pair_offset(int lane_row, int lane_col) {
        constexpr int lo = logical(DR, DC);
        constexpr int hi = logical(DR + MaxLaneRow, DC + MaxLaneCol);
        const int row = lane_row + DR, col = lane_col + DC;
        const int gap = [&]() {
            if constexpr (physical(lo) - lo == physical(hi) - hi)
                return physical(lo) - lo;
            else {
                const int index = logical(row, col);
                return physical(index) - index;
            }
        }();
        if constexpr (bulk) {
            const int strip_col = DC / width == (DC + MaxLaneCol) / width ? DC / width : col / width;
            return gap + strip_col * (BM * width) + row * width +
                   ((col % width) ^ (((row % rows) % 8) * 8));
        } else {
            return gap + row * BN + col;
        }
    }

    // Each copy in the staged prefix fits in one retired A or B slot.
    CUTLASS_DEVICE static int owner(int logical) {
        const int dst = physical(logical);
        if (dst < Stages * a_slot) return dst / a_slot;
        return (dst - Stages * a_slot) / b_slot;
    }

    CUTLASS_DEVICE static void prefetch(char* smem, Element const* c,
                                        int m0, int n0, int m, int n, int slot) {
        auto tile = reinterpret_cast<Element*>(smem);
        if constexpr (bulk) {
            if (threadIdx.x < 32) {
                CUTLASS_PRAGMA_UNROLL
                for (int col = 0; col < BN; col += width) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int row = 0; row < BM; row += rows) {
                        const int strip = col * BM + row * width;
                        if (strip >= staged || owner(strip) != slot) continue;
                        arch::aiu_bulk_tensor_load_bf16<rows, width>(
                            tile + physical(strip), c, m, n, m0 + row, n0 + col);
                    }
                }
            }
        } else {
            // The host requires 16-byte alignment on every row of C.
            for (int pos = threadIdx.x * 8; pos < staged; pos += blockDim.x * 8) {
                if (owner(pos) != slot) continue;
                const int row = m0 + pos / BN, col = n0 + pos % BN;
                const bool valid = row < m && col < n;
                auto src = valid ? c + int64_t(row) * n + col : c;
                auto dst = arch::smem_ptr_to_uint(tile + physical(pos));
                asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                             :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
            }
        }
    }
};

// The same Stage selects the mainloop prefetch, accumulator layout and writer.
template <class Stage, int WarpsM, int WarpsN>
constexpr auto grouped_bf16_mma_tile() {
    if constexpr (CUTE_STL_NAMESPACE::is_void_v<Stage>)
        return cute::Tile<cute::Int<WarpsM * 16>, cute::Int<WarpsN * 16>, cute::_16>{};
    else
        return typename Stage::template MmaTile<WarpsM, WarpsN>{};
}

template <class Base, class Stage, int ShapeN>
struct GroupedBf16AddCEpilogueNoTsm : Base {
    using Params = typename Base::Params;
    using SharedStorage = typename Base::SharedStorage;
    using CStage = Stage;
    Params const& epilogue_params;

    CUTLASS_HOST_DEVICE GroupedBf16AddCEpilogueNoTsm(Params const& p, SharedStorage const& s)
        : Base(p, s), epilogue_params(p) {}

    // This collective adds C before invoking the output converter.
    CUTLASS_DEVICE bool is_source_needed() { return true; }

    template <class Problem, class Tile, class Coord, class Fragment, class Mma, class Residue>
    CUTLASS_DEVICE void operator()(Problem, Tile tile, Coord coord, Fragment const& accum,
                                   Mma mma, Residue residue, int tid, char* smem) {
        using namespace cute;
        constexpr int BM = size<0>(Tile{}), BN = size<1>(Tile{});
        auto identity = make_identity_tensor(take<0, 2>(tile));
        auto coords = mma.get_thread_slice(tid).partition_C(identity);
        // C and D have the same packed row stride. Their pointers already include the expert/span offset.
        const int64_t tile_offset = int64_t(get<0>(coord)) * BM * ShapeN + int64_t(get<1>(coord)) * BN;
        if constexpr (CUTE_STL_NAMESPACE::is_void_v<Stage>) {
            // Partition the physical row layout once; every register then has
            // the same relative offset in C and D, even for an odd pitch.
            const auto pitch = get<0>(epilogue_params.dD);
            auto linear = make_layout(take<0, 2>(tile), make_stride(pitch, _1{}));
            auto offsets = mma.get_thread_slice(tid).partition_C(make_counting_tensor(linear));
            const int64_t lane_offset = tile_offset + *offsets.data();
            auto src = make_tensor(make_gmem_ptr(epilogue_params.ptr_C + lane_offset), offsets.layout());
            auto dst = make_tensor(make_gmem_ptr(epilogue_params.ptr_D + lane_offset), offsets.layout());
            const auto bounds = make_coord(get<0>(residue), get<1>(residue));
            cutlass::NumericConverter<float, cutlass::bfloat16_t> to_float;
            cutlass::NumericConverter<cutlass::bfloat16_t, float, cutlass::FloatRoundStyle::round_to_nearest> to_bf16;
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(accum); ++i) {
                const auto xy = coords(i);
                if (elem_less(xy, bounds)) {
                    dst(i) = to_bf16(accum(i) + to_float(src(i)));
                }
            }
        } else {
            // A partition of an identity tensor is an affine fragment layout:
            // lane origin + constant register coordinate. The last register gives
            // an upper bound for the origin since its translated position fits.
            constexpr auto ref = Mma{}.get_thread_slice(_0{}).partition_C(
                make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
            constexpr int count = size(ref);
            constexpr auto last = ref(Int<count - 1>{});
            constexpr int max_lr = BM - 1 - int(get<0>(last));
            constexpr int max_lc = BN - 1 - int(get<1>(last));
            const auto lane = coords(_0{});
            const int lr = get<0>(lane), lc = get<1>(lane);
            auto cache = reinterpret_cast<cutlass::bfloat16_t const*>(smem);
            // A warp may use a single swizzled base even when its rows cross an
            // AIU strip, provided no live A/B slot interrupts that span.
            constexpr int warp_rows = 16 * size<1>(ref), warp_cols = 16 * size<2>(ref);
            constexpr bool warp_in_one_staged_strip = CStage::fully_staged && CStage::bulk &&
                CStage::rows % warp_rows == 0 && CStage::width % warp_cols == 0;
            constexpr bool can_reuse_c_smem_base = CStage::template contiguous_span<warp_rows, warp_cols>();
            if constexpr (!warp_in_one_staged_strip) {
                // All lanes in a warp have the same origins above bit two.
                if ((lr & ~7) >= int(get<0>(residue)) ||
                    (!Base::kIsAlignedN && (lc & ~7) >= int(get<1>(residue)))) return;
            }
            const int strip = CStage::logical(lr, lc);
            const int swizzled_col = (lc % CStage::width) ^ ((lr & 7) * 8);
            const int lane_base = CStage::physical(strip) + (lr % CStage::rows) * CStage::width + swizzled_col;
            // Grouped C and D have the same packed row stride. Compute the lane
            // origin once so each register pair contributes only a constant offset.
            const int64_t lane_offset = tile_offset + int64_t(lr) * ShapeN + lc;
            uint32_t dependency = 0;
            auto load_pair = [&](auto index) {
                constexpr int i = decltype(index)::value;
                constexpr auto xy = ref(Int<i>{});
                constexpr int dr = get<0>(xy), dc = get<1>(xy);
                // The compact logical index is monotone in each tile coordinate.
                // Resolve entire fragments at compile time whenever possible.
                constexpr int first = CStage::logical(dr, dc);
                constexpr int last = CStage::logical(dr + max_lr, dc + max_lc);
                auto staged_pair = [&]() {
                    const int offset = CStage::template pair_offset<dr, dc, max_lr, max_lc>(lr, lc);
                    return *reinterpret_cast<uint32_t const*>(cache + offset + dependency);
                };
                auto global_pair = [&]() -> uint32_t {
                    const int row = lr + dr, col = lc + dc;
                    if (row >= int(get<0>(residue)) || col >= int(get<1>(residue))) return 0;
                    // StageC requires an 8-element-aligned pitch; a column pair is
                    // in bounds as a unit, including the final partially valid tile.
                    constexpr auto delta = int64_t(dr) * ShapeN + dc;
                    return *reinterpret_cast<uint32_t const*>(epilogue_params.ptr_C + (lane_offset + delta + dependency));
                };
                if constexpr (can_reuse_c_smem_base) {
                    static_assert(dr % 8 == 0 && dc % 8 == 0 && dc < CStage::width);
                    // Register-row offsets preserve the XOR; the column delta
                    // toggles only low column bits of the swizzled lane base.
                    const int offset = (lane_base ^ dc) + dr * CStage::width;
                    return *reinterpret_cast<uint32_t const*>(cache + offset + dependency);
                } else if constexpr (last < CStage::staged) {
                    return staged_pair();
                } else if constexpr (first >= CStage::staged) {
                    return global_pair();
                } else {
                    return CStage::logical(lr + dr, lc + dc) < CStage::staged ?
                           staged_pair() : global_pair();
                }
            };

            // Each (atom, row half) supplies two native BF16 pairs per lane.
            // Two adjacent N atoms together supply a full 64-byte row segment.
            constexpr int atoms_m = size<1>(ref), atoms_n = size<2>(ref);
            static_assert(size<0>(ref) == 8);
            // This specialization also uses the two-atom exchange on tail CTAs,
            // where the store predicates protect the output bounds.
            constexpr bool use_two_atom_store = warp_in_one_staged_strip && atoms_n % 2 == 0 &&
                                                CStage::more_k_tiles_than_stages;
            static_assert(!use_two_atom_store || is_same_v<decltype(stride<2>(coords)), ScaledBasis<_16, 1>>);
            typename Base::ThreadEpilogueOp convert(epilogue_params.thread);
            auto add_pack = [&](auto index, uint32_t c) {
                constexpr int i = decltype(index)::value;
                typename Base::FragmentAccumulator sum;
                sum[0] = accum(i) + __uint_as_float(c << 16);
                sum[1] = accum(i + 1) + __uint_as_float(c & 0xffff0000u);
                const auto packed = convert(sum);
                static_assert(sizeof(packed) == sizeof(uint32_t));
                return packed.raw_data()[0];
            };
            const bool odd = (tid & 1) != 0;
            auto quartet = [&](uint32_t a, uint32_t b) {
                const auto peer = __shfl_xor_sync(0xffffffffu, odd ? a : b, 1);
                return odd ? uint2{peer, b} : uint2{a, peer};
            };
            if constexpr (!CStage::fully_staged) {
                constexpr int batch = 4;
                static_assert(count % (2 * batch) == 0);
                for_each(make_int_sequence<count / (2 * batch)>{}, [&](auto group) {
                    constexpr int first = decltype(group)::value * batch;
                    uint32_t pairs[batch];
                    for_each(make_int_sequence<batch>{}, [&](auto j) {
                        pairs[j] = load_pair(Int<2 * (first + decltype(j)::value)>{});
                    });
                    uint32_t done = 0;
                    for_each(make_int_sequence<batch>{}, [&](auto j) {
                        constexpr int i = 2 * (first + decltype(j)::value);
                        constexpr auto xy = ref(Int<i>{});
                        const int row = lr + int(get<0>(xy)), col = lc + int(get<1>(xy));
                        const auto value = add_pack(Int<i>{}, pairs[j]);
                        if (row < int(get<0>(residue)) && (Base::kIsAlignedN || col < int(get<1>(residue)))) {
                            constexpr int64_t delta = int64_t(get<0>(xy)) * ShapeN + int(get<1>(xy));
                            auto* address = epilogue_params.ptr_D + (lane_offset + delta);
                            *reinterpret_cast<uint32_t*>(address) = value;
                        }
                        done |= value;
                    });
                    // These CTAs have whole warps. The runtime zero keeps the
                    // next batch of C loads behind the preceding packed results.
                    dependency = (blockDim.x & 31u) & done;
                });
            } else if constexpr (!use_two_atom_store) {
                // The final N tile's width is known at JIT time. Its last eight
                // columns can use native pairs when only half an atom is valid.
                auto store_atoms = [&](auto columns, auto full_rows) {
                    constexpr int valid_cols = decltype(columns)::value;
                    constexpr int tile_atoms = (valid_cols + 15) / 16;
                    constexpr int active_atoms = tile_atoms < atoms_n ? tile_atoms : atoms_n;
                    for_each(make_int_sequence<atoms_m * 2 * active_atoms>{}, [&](auto group) {
                        constexpr int g = decltype(group)::value;
                        constexpr int wm = g / (2 * active_atoms), half = (g / active_atoms) % 2;
                        constexpr int wn = g % active_atoms;
                        constexpr int i = 8 * (wm + atoms_m * wn) + 2 * half;
                        constexpr auto xy = ref(Int<i>{});
                        constexpr int dr = get<0>(xy), dc = get<1>(xy);
                        constexpr int64_t delta = int64_t(dr) * ShapeN + dc;
                        const int row = lr + dr, atom_col = (lc & ~7) + dc;
                        if constexpr (valid_cols < BN) {
                            if (atom_col >= valid_cols) return;
                        }
                        const auto left = add_pack(Int<i>{}, load_pair(Int<i>{}));
                        if constexpr (valid_cols % 16 == 8) {
                            if (atom_col + 8 == valid_cols) {
                                if (decltype(full_rows)::value || row < int(get<0>(residue)))
                                    *reinterpret_cast<uint32_t*>(epilogue_params.ptr_D + (lane_offset + delta)) = left;
                                return;
                            }
                        }
                        const auto right = add_pack(Int<i + 4>{}, load_pair(Int<i + 4>{}));
                        const auto value = quartet(left, right);
                        if (decltype(full_rows)::value || row < int(get<0>(residue))) {
                            auto* address = epilogue_params.ptr_D + (lane_offset + delta + (odd ? 6 : 0));
                            *reinterpret_cast<uint2*>(address) = value;
                        }
                    });
                };
                if constexpr (ShapeN % BN != 0) {
                    if (int(get<1>(residue)) < BN) {
                        store_atoms(Int<ShapeN % BN>{}, cute::false_type{});
                        return;
                    }
                } else if (int(get<0>(residue)) >= BM) {
                    store_atoms(Int<BN>{}, cute::true_type{});
                    return;
                }
                store_atoms(Int<BN>{}, cute::false_type{});
            } else {
                static_assert(ShapeN % 8 == 0);
                const bool second_atom = (tid & 2) != 0;
                auto row_vector = [&](auto index) {
                    constexpr int i = decltype(index)::value, j = i + 8 * atoms_m;
                    const uint32_t c0 = load_pair(Int<i>{}), c1 = load_pair(Int<i + 4>{});
                    const uint32_t c2 = load_pair(Int<j>{}), c3 = load_pair(Int<j + 4>{});
                    const auto left = quartet(add_pack(Int<i>{}, c0), add_pack(Int<i + 4>{}, c1));
                    const auto right = quartet(add_pack(Int<j>{}, c2), add_pack(Int<j + 4>{}, c3));
                    // Lane bit 1 pairs adjacent four-column groups within the same row.
                    // Keep one atom and send the other to its eight-column store owner.
                    const auto send = second_atom ? left : right;
                    const uint2 peer{__shfl_xor_sync(0xffffffffu, send.x, 2),
                                     __shfl_xor_sync(0xffffffffu, send.y, 2)};
                    return second_atom ? uint4{peer.x, peer.y, right.x, right.y}
                                       : uint4{left.x, left.y, peer.x, peer.y};
                };
                auto* dst = epilogue_params.ptr_D + tile_offset;
                auto write_tile = [&](auto full_tile) {
                    auto store = [&](int row, int col, uint4 value) {
                        if constexpr (!decltype(full_tile)::value) {
                            if (row >= int(get<0>(residue)) ||
                                (!Base::kIsAlignedN && col >= int(get<1>(residue)))) return;
                        }
                        auto* address = dst + int64_t(row) * ShapeN + col;
                        *reinterpret_cast<uint4*>(address) = value;
                    };
                    constexpr int groups_n = atoms_n / 2;
                    for_each(make_int_sequence<atoms_m * 2 * groups_n>{}, [&](auto group) {
                        constexpr int g = decltype(group)::value;
                        constexpr int wm = g / (2 * groups_n), half = (g / groups_n) % 2;
                        constexpr int wn = 2 * (g % groups_n);
                        constexpr int i = 8 * (wm + atoms_m * wn) + 2 * half;
                        constexpr auto xy = ref(Int<i>{});
                        const int row = lr + int(get<0>(xy));
                        const int col = (lc & ~7) + int(get<1>(xy)) + (tid & 3) * 8;
                        store(row, col, row_vector(Int<i>{}));
                    });
                };
                // The interior test is uniform across the CTA. All N-aligned
                // specializations only need the row test to choose the full path.
                if (int(get<0>(residue)) >= BM &&
                    (Base::kIsAlignedN || int(get<1>(residue)) >= BN))
                    write_tile(cute::true_type{});
                else
                    write_tile(cute::false_type{});
            }
        }
    }
};

} // namespace deep_gemm
