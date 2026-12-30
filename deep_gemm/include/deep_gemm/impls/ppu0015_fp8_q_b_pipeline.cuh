#pragma once

#include <deep_gemm/impls/ppu0015_int8_densegemm_cutlass3.cuh>

namespace deep_gemm::q_b_detail {

// The main CTA and split tail share a dispatch tag, not a refill schedule.
// Only a full M tile can recycle four stages while draining K1280.
template <int Alignment, bool Q8, bool Masked, bool Unroll>
struct Pipeline {
  template <int Rows>
  struct Tile {
    static constexpr bool Prefill = Alignment != 0 && Rows == 256;
    static constexpr bool PairedLoads = Alignment == 2;
    static constexpr bool WeightFirst = Alignment != 0 && Q8;
    static constexpr bool PrefillQ8 = Prefill && Q8;
    static constexpr bool FullQ8Prefill = PrefillQ8 && !Masked;
    static constexpr bool Drain = Prefill || (Unroll && Rows == 256);
    static constexpr bool DirectLoad = FullQ8Prefill, ReuseBarrier = Prefill;
    static constexpr int FixedK = FullQ8Prefill ? 1280 : 0;
    static constexpr int InitialStages = Prefill ? 4 : 2;

    CUTLASS_DEVICE static bool filled(int pipe) {
      return PrefillQ8 || (Prefill && pipe == 3);
    }

    CUTLASS_DEVICE static bool first_refill(int stage) {
      return Prefill ? stage == 3 : stage <= 0;
    }

    template <class Callback>
    CUTLASS_DEVICE static void refill(int count, Callback const& callback) {
      // K7 releases stage 3; K8 and K9 release stages 0 and 1.
      if (count <= (Prefill ? -1 : -2)) {
        const int stage = -2 - count;
        callback(Prefill ? (stage & 3) : stage);
      }
    }

    static constexpr bool PeelK = Prefill, UnrollK = Unroll, RefillAfterScale = PrefillQ8;
    // K1280 / BK128: peel K7..9 except for paired masked tiles and BF16,
    // which peel K9. Keep the loop in the caller so HGGC preserves scheduling.
    static constexpr int Steps = 10;
    static constexpr int DrainBegin = (FullQ8Prefill || (PrefillQ8 && !PairedLoads)) ? 7 : 9;
  };
};

} // namespace deep_gemm::q_b_detail
