#pragma once

#include "paged_mqa_moba_logits.hpp"
#include <type_traits>

namespace deep_gemm::paged_mqa_moba_logits {

struct Verify4Layout {
    int64_t rows, width, bytes, capacity;

    Verify4Layout(int64_t rows, int64_t context, bool compressed) : rows(rows), capacity(context) {
        TORCH_CHECK(rows > 0 && rows <= 65532 && rows % 4 == 0, "Verify4 expects complete query quartets");
        TORCH_CHECK(context > 0 && context <= 196608, "expected a context capacity in [1, 196608]");
        width = (context + 63) / 64 * 16;
        bytes = rows * (256 * 4 + 4 + width * (compressed ? 2 : 4));
    }

    template <class Meta>
    void launch(const torch::Tensor& q, const torch::Tensor& keys, Meta meta,
                const torch::Tensor& table, const torch::Tensor& slots, const torch::Tensor& lengths,
                const int* order, int* dst, const torch::Tensor& workspace, bool compressed) const {
        using D = PagedMqaMobaDispatch<false>;
        auto* packed = reinterpret_cast<unsigned*>(workspace.data_ptr());
        auto* factors = reinterpret_cast<float*>(packed + rows * 256);
        auto* scores = factors + rows;
        const char* mode = compressed ? "true" : "false";
        constexpr bool mx = std::is_same_v<Meta, int64_t>;
        const char* key_format = mx ? "true" : "false";
        const int key_rows = int(keys.numel() / (mx ? 136 : 256));
        const auto pack = fmt::format("split::pack<{}, {}>", mx ? 4 : 1, !q.is_contiguous());
        D::run(pack, rows, mx ? 256 : 64, q.data_ptr(), packed, factors, q.stride(0) / 4, q.stride(1) / 4);
        // Interleave requests so a short causal prefix fills the first waves of the grid.
        const int tiles = (width + 63) / 64;
        const dim3 grid = mx ? dim3(rows / 4, tiles) : dim3(tiles, rows / 4);
        D::run(fmt::format("split::score<{}, {}>", mode, key_format), grid, 128, packed, factors,
               keys.data_ptr(), meta, table.data_ptr<int>(), slots.data_ptr<int64_t>(),
               lengths.data_ptr<int>(), scores, int(width), table.stride(0),
               int(table.size(0)), key_rows, int(capacity));
        int items = width <= 4096 ? 4 : width <= 8192 ? 8 : width <= 16384 ? 16 : width <= 32768 ? 32 : 48;
        D::run(fmt::format("split::select<{}, {}, {}>", items, mode, key_format), rows, 1024, scores, order, dst, packed, factors,
               keys.data_ptr(), meta, table.data_ptr<int>(), slots.data_ptr<int64_t>(),
               lengths.data_ptr<int>(), int(width), table.stride(0),
               int(table.size(0)), key_rows, int(capacity));
    }
};

} // namespace deep_gemm::paged_mqa_moba_logits
