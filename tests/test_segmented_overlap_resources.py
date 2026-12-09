"""Public dispatch, precision, and replay across the BM80/BM96 overlap boundary."""
import pytest
import torch
import deep_gemm as dg
from segmented_accuracy import assert_fp8_close
from test_segmented_conditional_resources import inputs, check_current_metadata


@pytest.mark.parametrize('n,k', [(25088,3072), (29696,6144)])
def test_overlap_boundary(n,k,monkeypatch):
    if dg.get_num_sms() != 39:
        pytest.skip('Resource model validated on 39 CU')
    monkeypatch.setenv('DG_SEGMENTED_B_PANEL','1')
    for m in [65,79,80,81,95,80]:
        a,b,reference=inputs(m,n,k)
        out=torch.empty_like(reference)
        explicit=torch.empty_like(out)
        bm,wm,wn=(80,16,64) if m<=80 else (96,32,32)
        config=(39,bm,64,128,wm,wn,2,(0,0,0))
        def call():
            dg.experimental.fp8_gemm_nt_segmented_k256(a,b,out)
        call()
        assert_fp8_close(out,reference)
        dg.experimental.fp8_gemm_nt_segmented_k256_fused(a,b,explicit,config)
        assert torch.equal(out,explicit), 'Public dispatch must match the geometry rule'
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        out.fill_(float('nan'))
        graph.replay()
        assert_fp8_close(out,reference)


@pytest.mark.parametrize('m',[79,81])
def test_overlap_observes_current_metadata(m,monkeypatch):
    if dg.get_num_sms() != 39:
        pytest.skip('Resource model validated on 39 CU')
    monkeypatch.setenv('DG_SEGMENTED_B_PANEL','1')
    check_current_metadata(m,25088,3072)
