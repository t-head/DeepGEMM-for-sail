#include "../csrc/jit_kernels/heuristics/bf16_buffered_output.hpp"

using deep_gemm_bf16_common::buffered_output_stages;
static_assert(buffered_output_stages(27280,14336,3072,39,39,true,true) == 3);
static_assert(buffered_output_stages(27280,3072,14336,39,39,true,true) == 4);
static_assert(buffered_output_stages(27280,14336,3072,38,39,true,true) == 0);
static_assert(buffered_output_stages(27280,14336,3072,39,40,true,true) == 0);
static_assert(buffered_output_stages(27280,14336,3072,39,39,false,true) == 0);
static_assert(buffered_output_stages(27280,14336,3072,39,39,true,false) == 0);
constexpr bool nearby_shapes_bypass() {
    constexpr int deltas[] = {-1, 1, 64};
    for (int delta : deltas) {
        if (buffered_output_stages(27280+delta,14336,3072,39,39,true,true)) return false;
        if (buffered_output_stages(27280,14336+delta,3072,39,39,true,true)) return false;
        if (buffered_output_stages(27280,14336,3072+delta,39,39,true,true)) return false;
    }
    return true;
}
static_assert(nearby_shapes_bypass());
static_assert(buffered_output_stages(27280,14336,1024,39,39,true,true) == 0);
static_assert(buffered_output_stages(27280,3072,1024,39,39,true,true) == 0);
static_assert(buffered_output_stages(4096,7168,1024,39,39,true,true) == 0);
int main() {}
