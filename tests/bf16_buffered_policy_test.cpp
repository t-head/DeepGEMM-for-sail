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
using deep_gemm_bf16_common::buffered_output_automatic;
static_assert(buffered_output_automatic(27279,14344,3072));
static_assert(buffered_output_automatic(4096,7168,1024));
static_assert(!buffered_output_automatic(1025,256,1024));
static_assert(!buffered_output_automatic(4096,256,1024));
static_assert(!buffered_output_automatic(1025,512,1024));
static_assert(!buffered_output_automatic(1025,520,1024));
static_assert(!buffered_output_automatic(2048,640,1024));
static_assert(!buffered_output_automatic(4096,576,2048));
static_assert(!buffered_output_automatic(1025,3072,1024));
static_assert(!buffered_output_automatic(3328,1528,1024));
static_assert(buffered_output_automatic(3328,1536,1024));
static_assert(!buffered_output_automatic(12288,576,2048));
static_assert(!buffered_output_automatic(12288,760,1024));
static_assert(buffered_output_automatic(12288,768,1024));
static_assert(buffered_output_stages(1025,512,1024,39,39,true,true) == 4);
static_assert(!buffered_output_automatic(129,128,256));
static_assert(!buffered_output_automatic(64,7168,8192));
static_assert(!buffered_output_automatic(4096,7168,16384));
int main() {}
