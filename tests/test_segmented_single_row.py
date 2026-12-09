"""The direct striped specialization uses the existing Sail FP8 policy."""
import pytest
import torch
import deep_gemm as dg
from segmented_accuracy import assert_fp8_close
from test_segmented_reblock import operand
from test_segmented_k32_fused import pack


@pytest.mark.parametrize('n,k',[(128,256),(512,256),(5120,256),(256,768),
                               (5888,6144),(10112,8192),(12672,3072)])
def test_single_row_prequant_reference(n,k):
    gen=torch.Generator().manual_seed(97713)
    x=torch.randn(1,k,dtype=torch.bfloat16,generator=gen)
    w=torch.randn(n,k,dtype=torch.bfloat16,generator=gen)
    a,b=operand(x,True),operand(w)
    d=torch.empty(1,n,device='cuda',dtype=torch.bfloat16)
    dg.experimental.fp8_gemm_nt_segmented_k256(a,b,d)
    assert_fp8_close(d,x.cuda()@w.cuda().T)


@pytest.mark.parametrize('code',[0,1,72,73,177,254,255])
@pytest.mark.parametrize('k',[256,768])
def test_single_row_scale_compatibility(code,k):
    n=128
    a=torch.ones(1,k,device='cuda',dtype=torch.float8_e4m3fn)
    b=torch.ones(n,k,device='cuda',dtype=a.dtype)
    ea=torch.full((1,k//32),127,dtype=torch.uint8)
    eb=torch.full((n,k//32),127,dtype=torch.uint8);eb[17,0]=code
    sa,sb=pack(ea),pack(eb)
    storage=torch.full((1,k//256,384),float('nan'),device='cuda',dtype=a.dtype)
    segmented=storage[:,:,:256].copy_(a.view(1,-1,256))
    expected=torch.empty(1,n,device='cuda',dtype=torch.bfloat16)
    actual=torch.empty_like(expected)
    dg.fp8_fp4_gemm_nt((a,sa),(b,sb),expected,recipe=(1,1,32))
    call=lambda:dg.experimental.fp8_gemm_nt_segmented_k256((segmented,sa),(b,sb),actual)
    call();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):call()
    graph.replay()
    assert torch.equal(torch.isnan(actual),torch.isnan(expected))
    assert torch.equal(torch.isinf(actual),torch.isinf(expected))
    finite=torch.isfinite(expected)
    assert_fp8_close(actual[finite],expected[finite])
