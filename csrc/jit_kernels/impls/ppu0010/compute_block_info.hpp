#pragma once

#include <cstdint>
#include <string>

#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"

namespace deep_gemm {

class PPU0010_ComputeBlockInfoKernelRuntime final : public LaunchRuntime<PPU0010_ComputeBlockInfoKernelRuntime> {
public:
    struct ComputeBlockInfoArguments {
        const uint32_t* grouped_layout;
        const uint32_t num_groups;
        uint32_t* block_m_info;
    };

    struct Args {
        ComputeBlockInfoArguments launch_attr_args;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const int BlockM) {
        return fmt::format(
            R"(
extern "C"
__global__ void ppu0010_computeBlockInfoKernel(
    const uint32_t* __restrict__ group_num_list,
    const uint32_t group_num,
    uint32_t* __restrict__ block_info)
{{
    constexpr int32_t BlockM = {};
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t warp_id = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t num_warps = blockDim.x / 32;
    uint32_t group_val = tid < group_num ? group_num_list[tid] : 0;
    uint32_t block_val = (group_val + BlockM - 1) / BlockM;
    uint32_t warp_group_scan = group_val;
    uint32_t warp_block_scan = block_val;

    for (uint32_t offset = 1; offset < 32; offset *= 2) {{
        uint32_t tmp_group = __shfl_up_sync(0xFFFFFFFF, warp_group_scan, offset);
        uint32_t tmp_block = __shfl_up_sync(0xFFFFFFFF, warp_block_scan, offset);
        if (lane >= offset) {{
            warp_group_scan += tmp_group;
            warp_block_scan += tmp_block;
        }}
    }}

    __shared__ uint32_t warp_group_totals[32];
    __shared__ uint32_t warp_block_totals[32];

    if (lane == 31) {{
        warp_group_totals[warp_id] = warp_group_scan;
        warp_block_totals[warp_id] = warp_block_scan;
    }}
    __syncthreads();

    __shared__ uint32_t warp_group_prefix[32];
    __shared__ uint32_t warp_block_prefix[32];

    if (warp_id == 0) {{
        uint32_t group_sum = 0;
        uint32_t block_sum = 0;
        for (uint32_t w = 0; w < num_warps; ++w) {{
            warp_group_prefix[w] = group_sum;
            warp_block_prefix[w] = block_sum;
            group_sum += warp_group_totals[w];
            block_sum += warp_block_totals[w];
        }}
        if (tid == 0) {{
            *block_info = block_sum;
        }}
    }}
    __syncthreads();

    uint32_t group_prefix = warp_group_prefix[warp_id];
    uint32_t block_prefix = warp_block_prefix[warp_id];
    uint32_t warp_group_exclusive = warp_group_scan - group_val;
    uint32_t warp_block_exclusive = warp_block_scan - block_val;
    uint32_t global_group_prefix = group_prefix + warp_group_exclusive;
    uint32_t global_block_prefix = block_prefix + warp_block_exclusive;

    uint32_t base_offset = global_block_prefix * 4;
    uint32_t* output_info = block_info + 4;
    for (uint32_t i = 0; i < block_val; ++i) {{
        uint32_t block_idx = base_offset + i * 4;
        output_info[block_idx]     = tid;          // group_idx
        output_info[block_idx + 1] = group_val;    // group_num
        output_info[block_idx + 2] = global_block_prefix; // block_in_group
        output_info[block_idx + 3] = global_group_prefix; // prefix_group_sum
    }}
}}
)",
            BlockM);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.launch_attr_args.grouped_layout,
                                            args.launch_attr_args.num_groups, args.launch_attr_args.block_m_info));
    }
};

} // namespace deep_gemm
