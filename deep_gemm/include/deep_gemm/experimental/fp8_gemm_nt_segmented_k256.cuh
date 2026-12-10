#pragma once

#include <ppu_include.hpp>
#include <cute/ppu_tensor_mix.hpp>
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {

// Preserve the logical K tile count and map its outer coordinate to the
// physical segment pitch. B, scales, and the software pipeline use logical K.
template <class Tensor>
__device__ __forceinline__ auto segmented_a_tiles(const Tensor& a, int k) {
    using namespace cute;
    using namespace segmented_fp8_config;
    constexpr int tile_k = decltype(size<1>(a))::value;
    static_assert(tile_k <= kSegmentK && kSegmentK % tile_k == 0);
    const auto k_tiles = make_layout(make_shape(Int<kSegmentK / tile_k>{}, k / kSegmentK),
                                     make_stride(stride<2>(a), Int<kSegmentStrideBytes>{} * stride<1>(a)));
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
