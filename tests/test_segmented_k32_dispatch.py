"""Explicit fused auto-selection and ordinary strided-layout API checks."""
import pytest
import torch
import deep_gemm as dg
from segmented_accuracy import FP8_DIFF_LIMIT
from test_segmented_k32_fused import pack


@pytest.mark.parametrize("m,n,k", [
    (17,128,256), (33,5120,768), (65,128,512), (91,5120,1024),
    (127,256,768), (128,256,768), (129,256,768), (256,128,512),
])
@pytest.mark.parametrize("layout", ["contiguous", "strided_b_and_d"])
def test_public_segmented_against_independent_reference(m,n,k,layout):
    gen=torch.Generator().manual_seed(50619)
    a=torch.randn(m,k,generator=gen).to(torch.float8_e4m3fn)
    b=torch.randn(n,k,generator=gen).to(torch.float8_e4m3fn)
    sa=torch.randint(122,133,(m,k//32),generator=gen,dtype=torch.uint8)
    sb=torch.randint(122,133,(n,k//32),generator=gen,dtype=torch.uint8)
    storage=torch.full((m,k//256,384),float('nan'),device='cuda',dtype=a.dtype)
    x=storage[:,:,:256].copy_(a.cuda().view(m,k//256,256))
    if layout=='contiguous':
        w=b.cuda();out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
    else:
        w=torch.empty(n,k+16,device='cuda',dtype=b.dtype)[:,:k].copy_(b.cuda())
        out=torch.empty(m,n+8,device='cuda',dtype=torch.bfloat16)[:,:n]
    lhs=a.double()*torch.exp2(sa.double()-127).repeat_interleave(32,1)
    rhs=b.double()*torch.exp2(sb.double()-127).repeat_interleave(32,1)
    expected=(lhs@rhs.T).bfloat16().double()
    call = (dg.experimental.fp8_gemm_nt_segmented_k256_fused if layout=="contiguous"
            else dg.experimental.fp8_gemm_nt_segmented_k256)
    call((x,pack(sa)),(w,pack(sb)),out)
    got=out.cpu().double()
    error=(got-expected).square().sum()/(got.square()+expected.square()).sum()
    assert error < FP8_DIFF_LIMIT


def test_public_segmented_graph_replay_uses_current_inputs():
    m,n,k=91,5120,1024
    x=torch.ones(m,k//256,384,device='cuda',dtype=torch.float8_e4m3fn)[:,:,:256]
    w=torch.ones(n,k,device='cuda',dtype=x.dtype)
    sa=pack(torch.full((m,k//32),127,dtype=torch.uint8))
    sb=pack(torch.full((n,k//32),127,dtype=torch.uint8))
    out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
    call=lambda:dg.experimental.fp8_gemm_nt_segmented_k256_fused((x,sa),(w,sb),out)
    call()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):call()
    x.fill_(2);graph.replay()
    assert torch.all(out==2*k)
    sb.fill_(0x80808080-2**32);graph.replay()
    assert torch.all(out==4*k)
