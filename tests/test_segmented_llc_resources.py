"""Validate scheduling-key changes and current metadata using Sail FP8 accuracy."""
import pytest
import torch
import deep_gemm as dg
from segmented_accuracy import assert_fp8_close
from test_segmented_conditional_resources import inputs, check_current_metadata


@pytest.mark.parametrize('explicit', [True,False])
def test_llc_group_key_and_graph_replay(explicit):
    if dg.get_num_sms()!=39:
        pytest.skip('LLC resource domain validated on 39 CU')
    config=(39,32,64,128,16,32,3,(0,0,0))
    # Keep one process and repeat M87 after changing group4/group8/fallback.
    # The generated scheduler and its JIT key must agree at every transition.
    for m in [65,87,129,159,225,257,87]:
        a,b,ref=inputs(m,14080,6144)
        out=torch.empty_like(ref)
        def call():
            if explicit:
                dg.experimental.fp8_gemm_nt_segmented_k256_fused(a,b,out,config)
            else:
                dg.experimental.fp8_gemm_nt_segmented_k256(a,b,out)
        call()
        assert_fp8_close(out,ref)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        out.fill_(float('nan'))
        graph.replay()
        assert_fp8_close(out,ref)


@pytest.mark.parametrize('m',[87,159])
def test_llc_current_scale_metadata(m):
    if dg.get_num_sms()!=39:
        pytest.skip('LLC resource domain validated on 39 CU')
    config=(39,32,64,128,16,32,3,(0,0,0))
    check_current_metadata(m,14080,6144,config)
