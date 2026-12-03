#include <initializer_list>
#include "../csrc/jit_kernels/heuristics/bf16_buffered_output.hpp"
using deep_gemm_bf16_common::buffered_output_stages;
static_assert(buffered_output_stages(27280,14336,3072,39,39,true,true) == 3);
static_assert(buffered_output_stages(27280,3072,14336,39,39,true,true) == 4);
static_assert(buffered_output_stages(27280,14336,3072,38,39,true,true) == 0);
static_assert(buffered_output_stages(27280,14336,3072,39,40,true,true) == 0);
static_assert(buffered_output_stages(27280,14336,3072,39,39,false,true) == 0);
static_assert(buffered_output_stages(27280,14336,3072,39,39,true,false) == 0);
constexpr bool general_shapes_supported() {
    for (int m = 1; m <= 1025; m += 17)
        for (int n : {8, 256, 264, 3072, 14344})
            for (int k = 192; k <= 2048; k += 64)
                if (!buffered_output_stages(m,n,k,39,39,true,true)) return false;
    return true;
}
static_assert(general_shapes_supported());
static_assert(buffered_output_stages(0,256,192,39,39,true,true) == 0);
static_assert(buffered_output_stages(256,255,192,39,39,true,true) == 0);
static_assert(buffered_output_stages(256,256,128,39,39,true,true) == 0);
static_assert(buffered_output_stages(256,256,193,39,39,true,true) == 0);
int main() {}
