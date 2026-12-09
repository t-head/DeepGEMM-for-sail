#pragma once

#include <ppu_include.hpp>
#include <cute/ppu_tensor_mix.hpp>
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {

__device__ void compact_segmented_fp8(RepackArgs p) {
    constexpr int vectors_per_segment = 256 / sizeof(uint4);
    constexpr int input_segment_stride = 384 / sizeof(uint4);
    const auto* input = reinterpret_cast<const uint4*>(p.input);
    auto* output = reinterpret_cast<uint4*>(p.output);
    const int64_t count = int64_t(p.rows) * p.k / sizeof(uint4);
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    // Adjacent lanes copy adjacent 16-byte vectors within each logical segment.
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += step) {
        const auto segment = i / vectors_per_segment;
        const auto offset = i % vectors_per_segment;
        output[i] = input[segment * input_segment_stride + offset];
    }
}

// Preserve the logical K tile count and map its outer coordinate to the
// physical segment pitch. B, scales, and the software pipeline use logical K.
template <class Tensor>
__device__ __forceinline__ auto segmented_a_tiles(const Tensor& a, int k) {
    using namespace cute;
    constexpr int tile_k = decltype(size<1>(a))::value;
    static_assert(tile_k <= 256 && 256 % tile_k == 0);
    const auto k_tiles = make_layout(make_shape(Int<256 / tile_k>{}, k / 256),
                                     make_stride(stride<2>(a), Int<384>{} * stride<1>(a)));
    return make_tensor(a.data(), make_layout(get<0>(a.layout()), get<1>(a.layout()), k_tiles));
}

template <class Mainloop>
struct SegmentedFp8Mainloop : Mainloop {
    using Mainloop::Mainloop;

    template <class Shape, class Tile, class... Args>
    __device__ __forceinline__ auto load_init(const Shape& shape, const Tile& tile, const Args&... args) {
        using namespace cute;
        const auto inputs = Mainloop::load_init(shape, tile, args...);
        const auto k = get<2>(shape);
        // The pipeline can issue a zero-fill prefetch at the end of K.
        // Map that tile to exactly the descriptor width, as for dense A.
        auto& desc = this->gmem_tiled_copy_A.desc_;
        desc.dim_w = desc.stride_w;
        return make_tuple(segmented_a_tiles(get<0>(inputs), k), get<1>(inputs),
                          get<2>(inputs), get<3>(inputs));
    }
};

}  // namespace deep_gemm::dense_fused
