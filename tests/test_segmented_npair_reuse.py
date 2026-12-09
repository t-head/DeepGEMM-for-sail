"""Check N32 reuse boundaries and current graph metadata, using Sail accuracy."""
import pytest
import torch
import deep_gemm as dg
from segmented_accuracy import assert_fp8_close
from test_segmented_conditional_resources import inputs, pack, check_current_metadata


@pytest.mark.parametrize('bm,wm,wn', [(80,16,64), (112,16,64), (32,16,32)])
@pytest.mark.parametrize('m,k', [(17,256), (79,768), (113,2304)])
def test_npair_precision_and_metadata(bm,wm,wn,m,k):
    config=(dg.get_num_sms(),bm,64,128,wm,wn,2,(0,0,0))
    a,b,ref=inputs(m,256,k)
    out=torch.empty_like(ref)
    dg.experimental.fp8_gemm_nt_segmented_k256_fused(a,b,out,config)
    assert_fp8_close(out,ref)
    check_current_metadata(m,256,k,config)


@pytest.mark.parametrize('bm', [80,112])
def test_adjacent_n32_groups_have_distinct_scales(bm):
    m,n,k=79,256,256
    config=(dg.get_num_sms(),bm,64,128,16,64,2,(0,0,0))
    a=torch.ones(m,1,384,device='cuda',dtype=torch.float8_e4m3fn)[:,:,:256]
    b=torch.ones(n,k,device='cuda',dtype=a.dtype)
    ae=(torch.arange(m)[:,None]+torch.arange(k//32)[None,:])%4+125
    be=(torch.arange(n)[:,None]//32+torch.arange(k//32)[None,:])%4+126
    sa,sb=pack(ae.to(torch.uint8)),pack(be.to(torch.uint8))
    out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
    def call():
        dg.experimental.fp8_gemm_nt_segmented_k256_fused((a,sa),(b,sb),out,config)
    call()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):call()
    for shift in [0,1,0]:
        sb.copy_(pack((be+shift).to(torch.uint8)))
        expected=(32*(torch.exp2((ae-127).float()) @
                      torch.exp2((be+shift-127).float()).T)).to(torch.bfloat16).cuda()
        out.fill_(float('nan'))
        graph.replay()
        assert torch.equal(out,expected), 'Exact powers must follow the current N32 group'
