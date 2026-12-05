"""Independent checks for the native K32 promotion and segmented input path."""
import pytest
import torch
import deep_gemm as dg

CONFIG = (39, 32, 64, 128, 16, 32, 3, (0, 0, 0))


def pack(exp):
    words = exp.contiguous().view(torch.int32)
    result = torch.empty_strided(words.shape, (1, (words.size(0)+3)//4*4),
                                 device="cuda", dtype=torch.int32)
    return result.copy_(words)


def execute(a, sa, b, sb, config=CONFIG):
    m, k = a.shape
    storage = torch.full((m, k//256, 384), float("nan"), device="cuda", dtype=a.dtype)
    segmented = storage[:, :, :256].copy_(a.cuda().view(m, k//256, 256))
    result = torch.empty((m, b.size(0)), device="cuda", dtype=torch.bfloat16)
    dg.experimental.fp8_gemm_nt_segmented_k256_fused(
        (segmented, pack(sa)), (b.cuda(), pack(sb)), result, config)
    return result.cpu()


def test_default_geometry():
    a=torch.ones(17,512).to(torch.float8_e4m3fn)
    b=torch.ones(128,512).to(torch.float8_e4m3fn)
    sa=torch.full((17,16),127,dtype=torch.uint8)
    sb=torch.full((128,16),127,dtype=torch.uint8)
    assert torch.all(execute(a,sa,b,sb,None)==512)


@pytest.mark.parametrize("m,k", [(1,256),(17,512),(32,768),(65,1024),(91,1536),(129,2048)])
@pytest.mark.parametrize("mode", ["unit", "a_only", "b_only", "both"])
def test_scale_pipe_transitions(m, k, mode):
    gen = torch.Generator().manual_seed(7123)
    n = 256
    a = torch.randn(m,k,generator=gen).to(torch.float8_e4m3fn)
    b = torch.randn(n,k,generator=gen).to(torch.float8_e4m3fn)
    sa = torch.randint(124,131,(m,k//32),generator=gen,dtype=torch.uint8)
    sb = torch.randint(124,131,(n,k//32),generator=gen,dtype=torch.uint8)
    if mode in ("unit", "b_only"):
        sa.fill_(127)
    if mode in ("unit", "a_only"):
        sb.fill_(127)
    lhs = a.float()*torch.exp2(sa.float()-127).repeat_interleave(32,1)
    rhs = b.float()*torch.exp2(sb.float()-127).repeat_interleave(32,1)
    expected = (lhs@rhs.T).bfloat16()
    actual = execute(a,sa,b,sb)
    error = (actual.double()-expected.double()).square().sum() / (
        actual.double().square()+expected.double().square()).sum().clamp_min(1e-30)
    assert error < 1e-5
    # A few near-zero elements can round differently; bound their absolute
    # error by a single BF16 rounding unit of the absolute dot-product sum.
    bound = (lhs.abs()@rhs.abs().T)*.008 + 1e-6
    assert torch.all((actual.float()-expected.float()).abs() <= bound)


@pytest.mark.parametrize("exponent", [0,1,72,73,166,177,254,255])
def test_exceptional_scale_rows(exponent):
    m,n,k=65,128,512
    a=torch.ones(m,k).to(torch.float8_e4m3fn)
    b=torch.ones(n,k).to(torch.float8_e4m3fn)
    sa=torch.full((m,k//32),127,dtype=torch.uint8)
    sb=torch.full((n,k//32),127,dtype=torch.uint8)
    sa[-1,:]=exponent
    sb[1,:]=exponent
    # UE8M0 maps code 0 to 2**-127 and code 255 to NaN.
    # Compare special-value classification and exact powers of two to the
    # existing reference-order path, not a reassociated scale product.
    storage=torch.full((m,k//256,384),float("nan"),device="cuda",dtype=a.dtype)
    segmented=storage[:,:,:256].copy_(a.cuda().view(m,k//256,256))
    result=torch.empty(m,n,device="cuda",dtype=torch.bfloat16)
    dg.experimental.fp8_gemm_nt_segmented_k256((segmented,pack(sa)),(b.cuda(),pack(sb)),result)
    expected=result.cpu()
    actual=execute(a,sa,b,sb)
    assert torch.equal(torch.isnan(actual),torch.isnan(expected))
    assert torch.equal(torch.isinf(actual),torch.isinf(expected))
    good=torch.isfinite(expected)
    assert torch.equal(actual[good],expected[good])


def test_graph_replay_observes_mutation():
    m,n,k=17,128,512
    a=torch.ones(m,k//256,384,device="cuda",dtype=torch.float8_e4m3fn)[:,:,:256]
    b=torch.ones(n,k,device="cuda",dtype=a.dtype)
    sa=pack(torch.full((m,k//32),127,dtype=torch.uint8))
    sb=pack(torch.full((n,k//32),127,dtype=torch.uint8))
    out=torch.empty(m,n,device="cuda",dtype=torch.bfloat16)
    call=lambda: dg.experimental.fp8_gemm_nt_segmented_k256_fused((a,sa),(b,sb),out,CONFIG)
    call()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    a.fill_(2)
    graph.replay()
    assert torch.all(out == 2*k)
    sb.fill_(0x80808080-2**32)
    graph.replay()
    assert torch.all(out == 4*k)


def test_all_ue8m0_codes_pairwise():
    # Every A exponent meets every B exponent, including subnormal scale,
    # overflow, underflow and NaN; the reference keeps K32 operation order.
    m,n,k=256,256,256
    a=torch.ones(m,k).to(torch.float8_e4m3fn)
    b=torch.ones(n,k).to(torch.float8_e4m3fn)
    exponents=torch.arange(256,dtype=torch.uint8)
    sa=exponents[:,None].expand(m,k//32).contiguous()
    sb=exponents[:,None].expand(n,k//32).contiguous()
    bits=exponents.to(torch.int32)<<23
    bits[0]=0x00400000
    bits[255]=0x7fc00000
    scale=bits.view(torch.float32)
    term=(torch.full((m,1),32.)*scale[:,None])*scale[None,:]
    expected=torch.zeros(m,n)
    for _ in range(k//32):
        expected+=term
    expected=expected.bfloat16()
    actual=execute(a,sa,b,sb)
    assert torch.equal(torch.isnan(actual),torch.isnan(expected))
    assert torch.equal(torch.isinf(actual),torch.isinf(expected))
    good=torch.isfinite(expected)
    assert torch.equal(actual[good],expected[good])


@pytest.mark.parametrize("config", [
    (39,32,64,128,16,16,2,(0,0,0)),
    (39,64,64,128,16,16,3,(0,0,0)),
    (39,64,128,128,32,32,4,(0,0,0)),
    (39,96,64,128,16,16,3,(0,0,0)),
])
def test_multiple_warp_and_stage_geometries(config):
    gen=torch.Generator().manual_seed(931)
    m,n,k=65,128,512
    a=torch.randn(m,k,generator=gen).to(torch.float8_e4m3fn)
    b=torch.randn(n,k,generator=gen).to(torch.float8_e4m3fn)
    sa=torch.randint(124,131,(m,k//32),generator=gen,dtype=torch.uint8)
    sb=torch.randint(124,131,(n,k//32),generator=gen,dtype=torch.uint8)
    x=a.float()*torch.exp2(sa.float()-127).repeat_interleave(32,1)
    w=b.float()*torch.exp2(sb.float()-127).repeat_interleave(32,1)
    ref=(x@w.T).bfloat16().double()
    got=execute(a,sa,b,sb,config).double()
    error=(got-ref).square().sum()/(got.square()+ref.square()).sum()
    assert error<1e-5


@pytest.mark.parametrize("exponent", [73,127,134,135,166])
@pytest.mark.parametrize("side", ["a","b"])
def test_all_fp8_encodings(exponent,side):
    # A constant K row makes the exact result analytical for every E4M3FN
    # encoding, including signed zero, seven subnormal magnitudes and NaN.
    k=256
    values=torch.arange(256,dtype=torch.uint8).view(torch.float8_e4m3fn)
    if side=="a":
        a=values[:,None].expand(256,k).contiguous()
        b=torch.ones(128,k).to(torch.float8_e4m3fn)
        expected=(values.float()*2.**(exponent-127)*k)[:,None].expand(256,128)
    else:
        a=torch.ones(1,k).to(torch.float8_e4m3fn)
        b=values[:,None].expand(256,k).contiguous()
        expected=(values.float()*2.**(exponent-127)*k)[None,:]
    sa=torch.full((a.size(0),k//32),exponent if side=="a" else 127,dtype=torch.uint8)
    sb=torch.full((b.size(0),k//32),exponent if side=="b" else 127,dtype=torch.uint8)
    actual=execute(a,sa,b,sb)
    expected=expected.bfloat16()
    assert torch.equal(torch.isnan(actual),torch.isnan(expected))
    finite=torch.isfinite(expected)
    assert torch.equal(actual[finite],expected[finite])
