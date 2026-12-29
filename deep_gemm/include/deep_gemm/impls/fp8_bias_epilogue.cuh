/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include <deep_gemm/cute_free/epilogue/epilogue_traits.cuh>
#include <deep_gemm/impls/ppu0015_fp8_gemm.cuh>

namespace deep_gemm {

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

}  // namespace deep_gemm
