/*
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 */

#pragma once

#include "cute/algorithm/clear.hpp"
#include "cute/tensor.hpp"

//////////////////////////////////////////////////////////////////////////////
/////////////////////////////Int8 Dequant Accumulation////////////////////////
//////////////////////////////////////////////////////////////////////////////
/// This class provides API to promote (add) or scale (multiply_add) the results 
/// from the tensor cell accumulators to the main accumulators when the number 
/// of MMAs reaches the max number of MMA interval specified by user, after that
/// the tensor cell accumulators are zeroed.
//////////////////////////////////////////////////////////////////////////////

namespace cutlass::gemm::collective {

template <
    class EngineAccum,
    class LayoutAccum,
    typename ElementMmaAcc = int32_t,
    bool MergeExponent = false, bool DynamicMerge = false, bool ReuseNPair = false>
struct MixAccumulation {

  using TensorAccum = cute::Tensor<EngineAccum, LayoutAccum>;
  using TensorMmaAcc = cute::Tensor<ArrayEngine<ElementMmaAcc, cosize_v<LayoutAccum>>, LayoutAccum>;
  using ElementAccumulator = typename EngineAccum::value_type;

  static_assert(is_static<LayoutAccum>::value, "Accumulator Layout should be static");
  static_assert(is_rmem<TensorAccum>::value , "Accumulator tensor must be rmem resident.");

private:
  bool scale_merge_safe_ = false;
  TensorAccum& accum_;
  TensorMmaAcc accum_temp_;


  uint32_t accum_promotion_interval_;         // defines the max num of executed MMAs after which accum should be promoted.
  uint32_t mma_count_per_mainloop_iteration_; // num of MMAs per k_tile of mainloop
  uint32_t mma_count_;                        // current executed MMAs
  uint32_t reset_accum_flag_;                 // accum needs to be zeroed or not.

  // `multiply` scale the partial accumulators and `add` to main accumulator (FFMA).
  CUTLASS_DEVICE
  void scale_core(ElementAccumulator const &scale) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(accum_); ++i) {
      accum_(i) += accum_temp_(i) * scale;
    }
  }

  template <
    class EngineScale,
    class LayoutScale>
  CUTLASS_DEVICE
  void scale_core(const cute::Tensor<EngineScale, LayoutScale> &scale) {
    using TensorScale = cute::Tensor<EngineScale, LayoutScale>;

    static_assert(is_static<LayoutScale>::value, "Scale Layout should be static");
    static_assert(is_rmem<TensorScale>::value , "Scale tensor must be rmem resident.");

    static_assert(LayoutAccum{}.shape() == LayoutScale{}.shape(), "Accumulator and scale must have same shape.");

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(accum_); ++i) {
      accum_(i) += accum_temp_(i) * scale(i);
    }
  }

  template <
    class EngineScaleA,
    class LayoutScaleA,
    class EngineScaleB,
    class LayoutScaleB>
  CUTLASS_DEVICE
  void scale_core(const cute::Tensor<EngineScaleA, LayoutScaleA> &scaleA, const cute::Tensor<EngineScaleB, LayoutScaleB> &scaleB) {
    using TensorScaleA = cute::Tensor<EngineScaleA, LayoutScaleA>;
    using TensorScaleB = cute::Tensor<EngineScaleB, LayoutScaleB>;

    static_assert(is_static<LayoutScaleA>::value, "ScaleA Layout should be static");
    static_assert(is_static<LayoutScaleB>::value, "ScaleB Layout should be static");
    static_assert(is_rmem<TensorScaleA>::value, "ScaleA tensor must be rmem resident.");
    static_assert(is_rmem<TensorScaleB>::value, "ScaleB tensor must be rmem resident.");

    static_assert(compatible(LayoutAccum{}.shape(), LayoutScaleA{}.shape()), "Accumulator and scaleA must have compatible shape.");
    static_assert(compatible(LayoutAccum{}.shape(), LayoutScaleB{}.shape()), "Accumulator and scaleB must have compatible shape.");

#if DEEP_GEMM_SEGMENTED_K32
    if (MergeExponent || (DynamicMerge && scale_merge_safe_)) {
      // This template requires every B scale to be equal within each N32
      // group. A native MMA atom is N16-aligned, so all of its columns
      // share one B power. Reuse the combined scale across those outputs.
      // The preparation scan also bounds both UE8M0 codes to [73,177].
      // Finite E4M3 K32 partial sums are multiples of 2^-18 and below 2^23;
      // both powers in [2^-54,2^50] keep intermediates normal and exact.
      // Outside this proven range the caller selects the original order.
      auto a_slice=scaleA(cute::_,cute::_,cute::_0{});
      auto merged=cute::make_tensor<float>(a_slice.layout());
      CUTLASS_PRAGMA_UNROLL
      for (int n=0;n<size<2>(accum_);++n) {
        // Reuse an identical power product, preserving the original FMA order.
        // The caller proves N16 stride and N32 alignment; this branch already
        // proves current-input B scale equality and safe exponent bounds.
        if (!ReuseNPair || (n % 2 == 0)) {
          const uint32_t b_power=__float_as_uint(scaleB(cute::_0{},cute::_0{},n));
          CUTLASS_PRAGMA_UNROLL
          for (int i=0;i<size(filter_zeros(a_slice));++i)
            filter_zeros(merged)(i)=__uint_as_float(__float_as_uint(filter_zeros(a_slice)(i))+b_power-0x3f800000u);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int m=0;m<size<1>(accum_);++m) {
          CUTLASS_PRAGMA_UNROLL
          for (int i=0;i<size<0>(accum_);++i)
            accum_(i,m,n)=__fmaf_rn(accum_temp_(i,m,n),merged(i,m),accum_(i,m,n));
        }
      }
    } else {
      CUTLASS_PRAGMA_UNROLL
      for (int i=0;i<size(accum_);++i)
        accum_(i)=__fmaf_rn(__fmul_rn(accum_temp_(i),scaleA(i)),scaleB(i),accum_(i));
    }
#else
    CUTLASS_PRAGMA_UNROLL
    for (int i=0;i<size(accum_);++i)
      accum_(i)+=accum_temp_(i)*(scaleA(i)*scaleB(i));
#endif
  }

public:
  CUTLASS_DEVICE void set_scale_merge_safe(bool safe) { scale_merge_safe_ = safe; }
  CUTLASS_DEVICE
  MixAccumulation(
      TensorAccum &accum,
      uint32_t accum_promotion_interval,
      uint32_t mma_count_per_mainloop_iteration)
      : accum_(accum),
        accum_promotion_interval_(accum_promotion_interval),
        mma_count_per_mainloop_iteration_(mma_count_per_mainloop_iteration),
        mma_count_(0),
        reset_accum_flag_(0)
  {
    accum_temp_ = cute::make_fragment_like<ElementMmaAcc>(accum);
    clear(accum_temp_);
  }

  //
  // Methods (Common)
  //

  CUTLASS_DEVICE
  TensorMmaAcc& operator()() {
    return accum_temp_;
  }

  /// prepare the MMA accumulators when initialization or zeroing is required.
  CUTLASS_DEVICE
  bool prepare_if_needed() {
    if (reset_accum_flag_) {
      mma_count_ = 0;
      clear(accum_temp_);
    }
    return reset_accum_flag_;
  }

  //
  // Methods (for FFMA version)
  //

  /// scale (multiply_add) the results from the MMA accumulators to main accumulator if needed.
  CUTLASS_DEVICE
  void scale_if_needed(ElementAccumulator const &scale) {
    mma_count_ += mma_count_per_mainloop_iteration_;
    reset_accum_flag_ = __shfl_sync(0xffffffff, mma_count_ == accum_promotion_interval_, 0);
    if (reset_accum_flag_) {
      scale_core(scale);
      mma_count_ = 0;
    }
  }

  template <
    class EngineScale,
    class LayoutScale>
  CUTLASS_DEVICE
  void scale_if_needed(const cute::Tensor<EngineScale, LayoutScale> &scale) {
    mma_count_ += mma_count_per_mainloop_iteration_;
    reset_accum_flag_ = __shfl_sync(0xffffffff, mma_count_ == accum_promotion_interval_, 0);
    if (reset_accum_flag_) {
      scale_core(scale);
      mma_count_ = 0;
    }
  }

  template <
    class EngineScaleA,
    class LayoutScaleA,
    class EngineScaleB,
    class LayoutScaleB>
  CUTLASS_DEVICE
  void scale_if_needed(const cute::Tensor<EngineScaleA, LayoutScaleA> &scaleA, const cute::Tensor<EngineScaleB, LayoutScaleB> &scaleB) {
    mma_count_ += mma_count_per_mainloop_iteration_;
    reset_accum_flag_ = __shfl_sync(0xffffffff, mma_count_ == accum_promotion_interval_, 0);
    if (reset_accum_flag_) {
      scale_core(scaleA, scaleB);
      mma_count_ = 0;
    }
  }

  /// scale (multiply_add) the results from the MMA accumulators to main accumulator without checking the counter.
  CUTLASS_DEVICE
  void scale(ElementAccumulator const &scale) {
    scale_core(scale);
  }

  template <
    class EngineScale,
    class LayoutScale>
  CUTLASS_DEVICE
  void scale(const cute::Tensor<EngineScale, LayoutScale> &scale) {
    scale_core(scale);
  }

  template <
    class EngineScaleA,
    class LayoutScaleA,
    class EngineScaleB,
    class LayoutScaleB>
  CUTLASS_DEVICE
  void scale(const cute::Tensor<EngineScaleA, LayoutScaleA> &scaleA, const cute::Tensor<EngineScaleB, LayoutScaleB> &scaleB) {
    scale_core(scaleA, scaleB);
  }

  /// scale (multiply_add) the residue results from the MMA accumulators to main accumulator if needed.
  CUTLASS_DEVICE
  void scale_residue_if_needed(ElementAccumulator const &scale) {
    if (__shfl_sync(0xffffffff, mma_count_ > 0, 0)) {
      scale_core(scale);
    }
  }

  template <
    class EngineScale,
    class LayoutScale>
  CUTLASS_DEVICE
  void scale_residue_if_needed(const cute::Tensor<EngineScale, LayoutScale> &scale) {
    if (__shfl_sync(0xffffffff, mma_count_ > 0, 0)) {
      scale_core(scale);
    }
  }

  template <
    class EngineScaleA,
    class LayoutScaleA,
    class EngineScaleB,
    class LayoutScaleB>
  CUTLASS_DEVICE
  void scale_residue_if_needed(const cute::Tensor<EngineScaleA, LayoutScaleA> &scaleA, const cute::Tensor<EngineScaleB, LayoutScaleB> &scaleB) {
    if (__shfl_sync(0xffffffff, mma_count_ > 0, 0)) {
      scale_core(scaleA, scaleB);
    }
  }
};

} // namespace cutlass::gemm::collective
