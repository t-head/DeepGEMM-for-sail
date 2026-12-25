#pragma once

#include <cstdint>

namespace deep_gemm {

// Each expert owns [floor(start/256)+g, floor(end/256)+g+1) tile IDs.
// This leaves at most one unused tile per expert and needs no host routing read.
struct MGroupedNopadScheduler {
    const int* ends;
    const int64_t* weights;
    const int groups, m, blocks_n;
    const int lane = threadIdx.x % 32;
    const int row_end = lane < groups ? __ldg(ends + lane) : m;
    const int next_end = lane + 32 < groups ? __ldg(ends + lane + 32) : m;
    const int64_t total = (int64_t(m / 256) + groups) * blocks_n;
    const int ctas = gridDim.x;
    const int64_t address = lane < groups ? weights[lane] : 0;
    const int64_t upper_address = lane + 32 < groups ? weights[lane + 32] : 0;
    int64_t linear = blockIdx.x;

    __device__ __forceinline__ bool fetch_next_work(int& row, int& col, int& first_row,
                                                   int& rows, int64_t& weight) {
        for (; linear < total; linear += ctas) {
            const int tile = int(linear / blocks_n);
            int lo = 0, hi = groups;
            if (groups <= 64) {
                const unsigned mask = __ballot_sync(0xffffffffu, lane < groups && row_end / 256 + lane < tile);
                const unsigned high = __ballot_sync(0xffffffffu, lane + 32 < groups && next_end / 256 + lane + 32 < tile);
                lo = __popc(mask) + __popc(high);
            }
            while (groups > 64 && lo < hi) {
                const int mid = (lo + hi) / 2;
                if (ends[mid] / 256 + mid < tile) lo = mid + 1;
                else hi = mid;
            }
            if (lo == groups) return false;
            auto boundary = [&](int index) {
                if (groups > 64) return index < 0 ? 0 : ends[index];
                int a = __shfl_sync(0xffffffffu, row_end, index & 31);
                int b = __shfl_sync(0xffffffffu, next_end, index & 31);
                return index < 0 ? 0 : (index < 32 ? a : b);
            };
            const int start = boundary(lo - 1);
            const int end = boundary(lo);
            if (start < 0 || end < start || end > m) asm("ppu.trap;");
            row = (tile - lo - start / 256) * 256;
            if (row >= end - start) continue;
            col = (linear % blocks_n) * 256;
            int64_t address_lo = __shfl_sync(0xffffffffu, address, lo & 31);
            int64_t address_hi = __shfl_sync(0xffffffffu, upper_address, lo & 31);
            weight = groups > 64 ? weights[lo] : (lo < 32 ? address_lo : address_hi);
            first_row = start;
            rows = end - start;
            linear += ctas;
            return true;
        }
        return false;
    }
};

}  // namespace deep_gemm
