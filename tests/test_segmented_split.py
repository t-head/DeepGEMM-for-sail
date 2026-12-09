"""Public Split-K compatibility; precision policy stays with Sail FP8."""
import pytest
import torch
import deep_gemm as dg
from segmented_accuracy import assert_fp8_close
from test_segmented_k32_fused import pack


def inputs():
    # N5120/K8192 exceeds L2 and has a 1.6x geometric wave opportunity.
    n,k=5120,8192
    a=torch.ones(1,k,device='cuda',dtype=torch.float8_e4m3fn)
    b=torch.ones(n,k,device='cuda',dtype=a.dtype)
    storage=torch.full((1,k//256,384),float('nan'),device='cuda',dtype=a.dtype)
    segmented=storage[:,:,:256].copy_(a.view(1,-1,256))
    ea=torch.full((1,k//32),127,dtype=torch.uint8)
    eb=torch.full((n,k//32),127,dtype=torch.uint8)
    return a,b,segmented,ea,eb


@pytest.mark.parametrize('code',[0,72,73,176,255])
@pytest.mark.parametrize('side',['a','b'])
def test_split_exception_compatibility(code,side):
    a,b,segmented,ea,eb=inputs()
    (ea if side=='a' else eb)[0 if side=='a' else 17,0]=code
    sa,sb=pack(ea),pack(eb)
    expected=torch.empty(1,b.size(0),device='cuda',dtype=torch.bfloat16)
    actual=torch.empty_like(expected)
    dg.fp8_fp4_gemm_nt((a,sa),(b,sb),expected,recipe=(1,1,32))
    dg.experimental.fp8_gemm_nt_segmented_k256((segmented,sa),(b,sb),actual)
    assert torch.equal(torch.isnan(actual),torch.isnan(expected))
    assert torch.equal(torch.isinf(actual),torch.isinf(expected))
    finite=torch.isfinite(expected)
    assert_fp8_close(actual[finite],expected[finite])


def test_split_graph_refreshes_partial_flags():
    a,b,segmented,ea,eb=inputs()
    sa,sb=pack(ea),pack(eb)
    out=torch.empty(1,b.size(0),device='cuda',dtype=torch.bfloat16)
    call=lambda:dg.experimental.fp8_gemm_nt_segmented_k256((segmented,sa),(b,sb),out)
    call();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):call()
    segmented.fill_(2);graph.replay();assert torch.all(out==2*a.size(1))
    sb[17,0]=-1;graph.replay();assert torch.isnan(out[:,17]).all()
    assert torch.all(out[:,:17]==2*a.size(1)) and torch.all(out[:,18:]==2*a.size(1))
    sb[17,0]=0x7f7f7f7f;graph.replay();assert torch.all(out==2*a.size(1))
