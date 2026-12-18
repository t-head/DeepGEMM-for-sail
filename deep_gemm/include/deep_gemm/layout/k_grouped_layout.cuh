#pragma once

#include <cstdint>

#include <cutlass/cutlass.h>

namespace deep_gemm {

struct KGroupedTileCoord {
    uint32_t m_block;
    uint32_t n_block;
};

// N is traversed in strips of two M tiles; the final strip may have one row.
CUTLASS_HOST_DEVICE constexpr uint32_t k_grouped_tile_index(
        uint32_t m_block, uint32_t n_block, uint32_t m_blocks, uint32_t n_blocks) {
    constexpr uint32_t kStripRows = 2;
    const uint32_t first_row = m_block / kStripRows * kStripRows;
    const uint32_t rows = m_blocks - first_row == 1 ? 1 : kStripRows;
    return first_row * n_blocks + n_block * rows + m_block - first_row;
}

CUTLASS_HOST_DEVICE constexpr KGroupedTileCoord k_grouped_swizzled_coord(
        uint32_t tile, uint32_t m_blocks, uint32_t n_blocks) {
    constexpr uint32_t kStripRows = 2;
    const uint32_t strip_size = n_blocks * kStripRows;
    const uint32_t first_row = tile / strip_size * kStripRows;
    const uint32_t rows = m_blocks - first_row == 1 ? 1 : kStripRows;
    const uint32_t offset = tile % strip_size;
    return {first_row + offset % rows, offset / rows};
}

}  // namespace deep_gemm
