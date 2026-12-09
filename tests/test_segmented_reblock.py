"""Public two-family dispatch, value accuracy, exceptional rows and replay."""
import pytest
import torch
import deep_gemm as dg
from deep_gemm.utils.math import per_token_cast_to_fp8
from segmented_accuracy import assert_fp8_close
from test_segmented_k32_fused import pack


def operand(x, segmented=False):
    q,s=per_token_cast_to_fp8(x,use_ue8m0=True,gran_k=32)
    exp=(s.float().view(torch.int32)>>23).to(torch.uint8)
    if segmented:
        backing=torch.full((x.size(0),x.size(1)//256,384),float('nan'),device='cuda',dtype=q.dtype)
        q=backing[:,:,:256].copy_(q.cuda().view(x.size(0),-1,256))
    return q.cuda(),pack(exp)


@pytest.mark.parametrize('m,n,k',[(17,512,256),(129,1280,512),(193,5120,768),(512,512,256),
                                (1024,1280,1024),(512,5120,3072),(512,11520,6144),
                                (272,3968,1024),(287,4352,2048),(288,4736,4096),(289,4736,4096),
                                (97,4352,1024),(127,8192,2048),(129,8192,2048),
                                (31,4352,1024),(49,4352,4096),(143,4992,1024),
                                (287,128,256),(49,384,256),(33,640,256)])
def test_public_reblock_against_prequant_bf16(m,n,k):
    gen=torch.Generator().manual_seed(61331)
    x=torch.randn(m,k,dtype=torch.bfloat16,generator=gen)
    w=torch.randn(n,k,dtype=torch.bfloat16,generator=gen)
    a,b=operand(x,True),operand(w)
    out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
    dg.experimental.fp8_gemm_nt_segmented_k256(a,b,out)
    assert_fp8_close(out,x.cuda()@w.cuda().T)


@pytest.mark.parametrize('m,n',[(512,512),(33,384)])
@pytest.mark.parametrize('code',[0,1,72,73,177,254,255])
@pytest.mark.parametrize('side',['a','b'])
def test_reblock_exception_does_not_corrupt_neighbour_rows(m,n,code,side):
    # At M=N=512 this selects preparation. A bad B scale shares an N128
    # maximum, so preserving only the original B row would be insufficient.
    k=256
    a=torch.ones(m,k,device='cuda',dtype=torch.float8_e4m3fn)
    b=torch.ones(n,k,device='cuda',dtype=a.dtype)
    ea=torch.full((m,k//32),127,dtype=torch.uint8)
    eb=torch.full((n,k//32),127,dtype=torch.uint8)
    (ea if side=='a' else eb)[min(m-1,129) if side=='a' else 129,0]=code
    sa,sb=pack(ea),pack(eb)
    storage=torch.full((m,1,384),float('nan'),device='cuda',dtype=a.dtype)
    segmented=storage[:,:,:256].copy_(a.view(m,1,k))
    expected=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
    actual=torch.empty_like(expected)
    dg.fp8_fp4_gemm_nt((a,sa),(b,sb),expected,recipe=(1,1,32))
    dg.experimental.fp8_gemm_nt_segmented_k256((segmented,sa),(b,sb),actual)
    assert torch.equal(torch.isnan(actual),torch.isnan(expected))
    assert torch.equal(torch.isinf(actual),torch.isinf(expected))
    finite=torch.isfinite(expected)
    assert_fp8_close(actual[finite],expected[finite])


@pytest.mark.parametrize('m,n,k',[(512,512,256),(287,4352,2048),(97,4352,1024),(31,4352,1024),(143,4992,1024),(49,384,256)])
def test_reblock_graph_recomputes_data_and_flags(m,n,k):
    a=torch.ones(m,k//256,384,device='cuda',dtype=torch.float8_e4m3fn)[:,:,:256]
    b=torch.ones(n,k,device='cuda',dtype=a.dtype)
    sa=pack(torch.full((m,k//32),127,dtype=torch.uint8))
    sb=pack(torch.full((n,k//32),127,dtype=torch.uint8))
    out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
    call=lambda:dg.experimental.fp8_gemm_nt_segmented_k256((a,sa),(b,sb),out)
    call();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):call()
    a.fill_(2);graph.replay();assert torch.all(out==2*k)
    sb[129,0]=-1;graph.replay()
    assert torch.isnan(out[:,129]).all()
    assert torch.all(out[:,:129]==2*k) and torch.all(out[:,130:]==2*k)
    sb[129,0]=0x7f7f7f7f;graph.replay();assert torch.all(out==2*k)
