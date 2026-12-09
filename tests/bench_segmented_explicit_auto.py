"""Replay the frozen manifest through the explicit fused API's default selector.

No per-case timing table is read. The C++ API compares its documented
architectural cost estimates. Ordinary segmented dispatch is unchanged.
The common harness retains its input distribution, checks and event timing.
"""
import deep_gemm as dg
import bench_network_dense as bench
if __name__=="__main__":
    dg.experimental.fp8_gemm_nt_segmented_k256=dg.experimental.fp8_gemm_nt_segmented_k256_fused
    bench.main()
