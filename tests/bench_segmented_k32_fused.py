"""Replay the frozen Segmented manifest through the explicit native K32 API.

This experiment uses two stated geometries, not a fitted timing table:
M < 128 uses (BM,BN)=(32,64); otherwise it uses (64,128), allowing at least
two full M64 tiles to share the wider N panel. Both use K128 and 3 stages.
All public inputs, sampled references and timing rules come from the common
network harness. This script does not change production API dispatch.
"""
import deep_gemm as dg
import bench_network_dense as bench


def native_candidate(a,b,d):
    m=d.shape[0]
    sms=dg.get_num_sms()
    if m<128:
        config=(sms,32,64,128,16,32,3,(0,0,0))
    else:
        config=(sms,64,128,128,32,32,3,(0,0,0))
    return dg.experimental.fp8_gemm_nt_segmented_k256_fused(a,b,d,config)


if __name__=="__main__":
    dg.experimental.fp8_gemm_nt_segmented_k256=native_candidate
    bench.main()
