"""Current metadata, queue-boundary shapes, tail rows, and public accuracy."""
import pytest
import torch
import deep_gemm as dg
from test_segmented_conditional_resources import pack, inputs
from segmented_accuracy import assert_fp8_close

@pytest.mark.parametrize('m,n,k',[(383,29952,256),(385,29824,256),
                                 (385,29952,256),(3075,19072,2304)])
def test_current_queue_flags_and_dense_replay(monkeypatch,m,n,k):
    monkeypatch.setenv('DG_SEGMENTED_REPAIR_SCAN','100')
    a=torch.ones(m,k//256,384,device='cuda',dtype=torch.float8_e4m3fn)[:,:,:256]
    b=torch.ones(n,k,device='cuda',dtype=a.dtype)
    sa=pack(torch.full((m,k//32),127,dtype=torch.uint8))
    sb=pack(torch.full((n,k//32),127,dtype=torch.uint8))
    out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
    def call():dg.experimental.fp8_gemm_nt_segmented_k256((a,sa),(b,sb),out)
    call();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):call()
    for mode in ['safe','a_tail','b_row','both','all_a','safe_again']:
        sa.fill_(0x7f7f7f7f);sb.fill_(0x7f7f7f7f)
        if mode in ['a_tail','both']:sa[m-1,-1]=-1
        if mode in ['b_row','both']:sb[129,-1]=-1
        if mode=='all_a':sa.fill_(-1)
        out.fill_(-7);graph.replay()
        mask=torch.zeros_like(out,dtype=torch.bool)
        if mode in ['a_tail','both']:mask[m-1,:]=True
        if mode in ['b_row','both']:mask[:,129]=True
        if mode=='all_a':mask.fill_(True)
        assert torch.equal(torch.isnan(out),mask)
        assert torch.all(out[~mask]==k)

@pytest.mark.parametrize('m,n,k',[(1537,29952,768),(3075,19072,2304)])
@pytest.mark.parametrize('mode',[0,1,100])
def test_public_queue_uses_sail_fp8_accuracy(monkeypatch,m,n,k,mode):
    monkeypatch.setenv('DG_SEGMENTED_REPAIR_SCAN',str(mode))
    a,b,ref=inputs(m,n,k)
    out=torch.empty_like(ref)
    dg.experimental.fp8_gemm_nt_segmented_k256(a,b,out)
    assert_fp8_close(out,ref)
