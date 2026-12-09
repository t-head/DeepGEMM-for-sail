import argparse
import csv
import statistics
import sys

import pytest
import torch
import deep_gemm as dg
from segmented_accuracy import assert_fp8_close, FP8_DIFF_LIMIT


def packed_operand(rows, k, fp4, gran=32):
    # Vary exponents across both rows and K groups to expose lane/scale swaps.
    device = "cuda"
    groups = (k + gran - 1) // gran
    exps = torch.randint(124, 131, (rows, groups), device=device, dtype=torch.int32)
    cols = (groups + 3) // 4
    padded = torch.nn.functional.pad(exps, (0, 4 * cols - groups), value=127)
    word = torch.zeros((rows, cols), device=device, dtype=torch.int32)
    for i in range(4):
        word |= padded[:, i::4] << (i * 8)
    sf = torch.empty_strided(word.shape, (1, max(4, (rows+3)//4*4)), dtype=word.dtype, device=device)
    sf.copy_(word)
    if fp4:
        bits = torch.randint(0, 16, (rows,k), device=device, dtype=torch.int32)
        lut = torch.tensor([0,.5,1,1.5,2,3,4,6], device=device)
        decoded = lut[(bits & 7).long()] * torch.where(bits < 8, 1., -1.)
        q = (bits[:,::2] | (bits[:,1::2] << 4)).to(torch.int8)
    else:
        q = torch.randn(rows,k,device=device).to(torch.float8_e4m3fn)
        decoded = q.float()
    return (q,sf), decoded * torch.exp2((exps-127).float()).repeat_interleave(gran,1)[:,:k]


def make_case(kind, m, n, k, a4=False, b4=False, fp32=False, with_c=True,
              prepacked=False, exact_segmented=True):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    size_n = n // 2 if kind == "swiglu" else n
    out = torch.empty(m,size_n,device="cuda",dtype=torch.float32 if fp32 else torch.bfloat16)
    bias = torch.randn(1,n,device="cuda",dtype=out.dtype)
    arrays = [out]
    reset = lambda: None
    if kind in ("raw_scaled_gemm","segmented_k256"):
        a, x = packed_operand(m,k,a4)
        b, w = packed_operand(n,k,b4)
        arrays.extend((*a,*b))
        pre=dg.experimental.prepare_scaled_weight_nt(b) if prepacked else None
        if kind == "segmented_k256":
            s = k // 256
            storage = torch.full((m,s,384),float("nan"),device="cuda",dtype=a[0].dtype)
            segmented = storage[:,:,:256]
            segmented.copy_(a[0].view(m,s,256))
            run = (lambda: dg.experimental.fp8_fp4_gemm_nt_prepacked((segmented,a[1]),b,pre,out,None,True)) if prepacked else (
                lambda: dg.experimental.fp8_gemm_nt_segmented_k256((segmented,a[1]),b,out))
        else:
            if with_c:
                arrays.append(bias)
            run = (lambda: dg.experimental.fp8_fp4_gemm_nt_prepacked(a,b,pre,out,bias if with_c else None)) if prepacked else (
                lambda: dg.fp8_fp4_gemm_nt(a,b,out,c=bias if with_c else None,recipe=(1,1,32)))
        ref = x @ w.T
        if kind == "raw_scaled_gemm" and with_c:
            ref += bias.float()
    else:
        a = torch.randn(m,k,**opts)
        b = torch.randn(n,k,**opts)
        arrays.extend((a,b))
        z = a.float() @ b.float().T
        if kind == "dense_bf16_bias":
            arrays.append(bias)
            run = lambda: dg.bf16_gemm_nt(a,b,out,c=bias)
            ref = z + bias.float()
        elif kind == "swiglu":
            run = lambda: dg.experimental.bf16_gemm_nt_with_swiglu_n5632_k1024(a,b,out)
            g,u = z.chunk(2,dim=1)
            ref = torch.nn.functional.silu(g)*u
        else:
            assert kind in ("add_norm","bias_add_norm")
            residual = torch.randn_like(out)
            initial = residual.clone()
            gamma = torch.randn(n,**opts)
            arrays.extend((gamma,residual,residual))
            if kind == "add_norm":
                run = lambda: dg.experimental.bf16_gemm_nt_with_add_norm_n1024_k2816(a,b,gamma,residual,out)
            else:
                arrays.append(bias)
                run = lambda: dg.experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024(a,b,bias[0],gamma,residual,out)
                z += bias.float()
            r = (z + initial.float()).bfloat16()
            reset = lambda: residual.copy_(initial)
            ref = r.float()*torch.rsqrt(r.float().square().mean(-1,keepdim=True)+1e-6)*gamma.float()

    def check():
        def compare(actual, target):
            target = target.to(actual.dtype).float()
            actual = actual.float()
            error = (actual-target).square().sum()/(actual.square()+target.square()).sum().clamp_min(1e-20)
            if kind == "segmented_k256":
                assert_fp8_close(actual, target)
            else:
                assert error.item() < 1e-5, (kind,m,n,k,error.item())
        reset()
        run()
        compare(out,ref)
        if kind in ("add_norm","bias_add_norm"):
            compare(residual,r)
        if kind == "segmented_k256" and exact_segmented:
            expected = torch.empty_like(out)
            dg.fp8_fp4_gemm_nt(a,b,expected,c=None,recipe=(1,1,32))
            # Layout equivalence uses the same Sail FP8 value criterion.
            # It does not require identical floating-point accumulation order.
            compare(out,expected)
    return run, reset, check, sum(t.numel()*t.element_size() for t in arrays)


def replay_case(fields):
    torch.backends.cuda.matmul.allow_tf32 = False
    if fields["variant"] == "prepare_scaled_weight":
        b,w=packed_operand(int(fields["n"]),int(fields["k"]),bool(int(fields.get("b4",0))))
        converted,flags=dg.experimental.prepare_scaled_weight_nt(b)
        assert torch.equal(converted,w.bfloat16())
        assert torch.count_nonzero(flags).item()==0
        return
    _,_,check,_ = make_case(fields["variant"],int(fields["m"]),int(fields["n"]),int(fields["k"]),
                            bool(int(fields.get("a4",0))),bool(int(fields.get("b4",0))),
                            bool(int(fields.get("fp32_out",0))),bool(int(fields.get("with_c",1))),
                            bool(int(fields.get("prepacked_b",0))))
    check()


SHAPES = [
    ("dense_bf16_bias",1024,1024,False,False), ("add_norm",1024,2816,False,False),
    ("bias_add_norm",1024,1024,False,False), ("swiglu",5632,1024,False,False),
    ("raw_scaled_gemm",5120,3072,False,False), ("raw_scaled_gemm",5120,3072,False,True),
    ("raw_scaled_gemm",5120,3072,True,True), ("segmented_k256",5120,3072,False,False),
]


@pytest.mark.parametrize("m",[1,17])
@pytest.mark.parametrize("kind,n,k,a4,b4",SHAPES)
def test_contract(kind,n,k,a4,b4,m):
    torch.backends.cuda.matmul.allow_tf32 = False
    make_case(kind,m,n,k,a4,b4)[2]()


@pytest.mark.parametrize("m,n,k", [
    (2,5120,3072), (16,14080,6144),
    (33,25600,6144), (40,25600,6144), (48,25600,6144),
])
def test_segmented_k256_full_panel(m,n,k):
    torch.backends.cuda.matmul.allow_tf32 = False
    make_case("segmented_k256",m,n,k,exact_segmented=m<=16)[2]()


@pytest.mark.parametrize("m,n,k", [(65,2560,2048),(96,7168,5120)])
@pytest.mark.parametrize("fp32", [False,True])
def test_native_fp4_row_reuse_full_product(m,n,k,fp32):
    torch.backends.cuda.matmul.allow_tf32 = False
    make_case("raw_scaled_gemm",m,n,k,True,True,fp32)[2]()


@pytest.mark.parametrize("a4,b4", [(False,False),(False,True),(True,True)])
@pytest.mark.parametrize("m", [1,2,3,4,16,61,128])
@pytest.mark.parametrize("fp32", [False,True])
def test_explicit_prepacked_weight(m,a4,b4,fp32):
    n,k=128,512
    a,_=packed_operand(m,k,a4)
    b,_=packed_operand(n,k,b4)
    # The first weight row must be replayed from the original low-bit data.
    # A finite but large UE8M0 exponent exceeds the proven BF16 range.
    b[1][0,0]=int.from_bytes(bytes([190 if b4 else 180]*4),"little",signed=True)
    pre=dg.experimental.prepare_scaled_weight_nt(b)
    assert pre[1][0].item()==1
    dtype=torch.float32 if fp32 else torch.bfloat16
    bias=torch.randn(1,n,device="cuda",dtype=dtype)
    expected=torch.empty(m,n,device="cuda",dtype=dtype)
    actual=torch.empty_like(expected)
    dg.fp8_fp4_gemm_nt(a,b,expected,c=bias,recipe=(1,1,32))
    dg.experimental.fp8_fp4_gemm_nt_prepacked(a,b,pre,actual,bias)
    e=(actual.float()-expected.float()).square().sum()/(
        actual.float().square()+expected.float().square()).sum().clamp_min(1e-30)
    assert e.item()<1e-5,(m,a4,b4,fp32,e.item())


@pytest.mark.parametrize("m", [1,2,3,4,61,128])
def test_explicit_prepacked_segmented(m):
    n,k=128,512
    a,_=packed_operand(m,k,False)
    b,_=packed_operand(n,k,False)
    storage=torch.empty(m,k//256,384,device="cuda",dtype=a[0].dtype)
    segmented=storage[:,:,:256].copy_(a[0].view(m,k//256,256))
    pre=dg.experimental.prepare_scaled_weight_nt(b)
    expected=torch.empty(m,n,device="cuda",dtype=torch.bfloat16)
    actual=torch.empty_like(expected)
    dg.experimental.fp8_gemm_nt_segmented_k256((segmented,a[1]),b,expected)
    dg.experimental.fp8_fp4_gemm_nt_prepacked((segmented,a[1]),b,pre,actual,None,True)
    e=(actual.float()-expected.float()).square().sum()/(
        actual.float().square()+expected.float().square()).sum().clamp_min(1e-30)
    assert e.item()<FP8_DIFF_LIMIT,(m,e.item())


def test_explicit_prepacked_graph_replay_updates_a():
    m,n,k=17,128,512
    a,_=packed_operand(m,k,False)
    b,_=packed_operand(n,k,True)
    pre=dg.experimental.prepare_scaled_weight_nt(b)
    bias=torch.randn(1,n,device="cuda",dtype=torch.bfloat16)
    actual=torch.empty(m,n,device="cuda",dtype=torch.bfloat16)
    expected=torch.empty_like(actual)
    run=lambda:dg.experimental.fp8_fp4_gemm_nt_prepacked(a,b,pre,actual,bias)
    run()  # Build every specialization before graph capture.
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    for seed in (11,23):
        torch.manual_seed(seed)
        changed,_=packed_operand(m,k,False)
        a[0].copy_(changed[0]);a[1].copy_(changed[1])
        graph.replay()
        dg.fp8_fp4_gemm_nt(a,b,expected,c=bias,recipe=(1,1,32))
        torch.cuda.synchronize()
        e=(actual.float()-expected.float()).square().sum()/(
            actual.float().square()+expected.float().square()).sum().clamp_min(1e-30)
        assert e.item()<1e-5,(seed,e.item())


@pytest.mark.parametrize("a4,b4", [(False,False),(False,True),(True,True)])
def test_explicit_prepacked_zero_nan_scale(a4,b4):
    m,n,k=61,128,512
    a,_=packed_operand(m,k,a4)
    b,_=packed_operand(n,k,b4)
    b[1][0,0]=0
    b[1][1,0]=-1  # Four UE8M0 bytes with exponent code 255.
    pre=dg.experimental.prepare_scaled_weight_nt(b)
    assert pre[1][:2].tolist()==[1,1]
    expected=torch.empty(m,n,device="cuda",dtype=torch.bfloat16)
    actual=torch.empty_like(expected)
    dg.fp8_fp4_gemm_nt(a,b,expected,c=None,recipe=(1,1,32))
    dg.experimental.fp8_fp4_gemm_nt_prepacked(a,b,pre,actual)
    assert torch.equal(torch.isnan(actual),torch.isnan(expected))
    assert torch.equal(torch.isinf(actual),torch.isinf(expected))
    assert torch.equal(torch.signbit(actual[torch.isinf(actual)]),
                       torch.signbit(expected[torch.isinf(expected)]))
    good=torch.isfinite(expected)&torch.isfinite(actual)
    e=(actual[good].float()-expected[good].float()).square().sum()/(
        actual[good].float().square()+expected[good].float().square()).sum().clamp_min(1e-30)
    assert e.item()<1e-5,(a4,b4,e.item())


def test_explicit_prepacked_rejects_inplace_addend_for_small_m():
    a,_=packed_operand(1,512,False)
    b,_=packed_operand(128,512,False)
    pre=dg.experimental.prepare_scaled_weight_nt(b)
    out=torch.zeros(1,128,device="cuda",dtype=torch.bfloat16)
    with pytest.raises(RuntimeError,match="disjoint row bias"):
        dg.experimental.fp8_fp4_gemm_nt_prepacked(a,b,pre,out,out)


def test_bf16_alias_and_empty_k():
    a = torch.empty((3,0),device="cuda",dtype=torch.bfloat16)
    b = a.new_empty((128,0))
    bias = torch.randn((1,128),device="cuda",dtype=torch.float32)
    d = torch.empty((3,128),device="cuda",dtype=bias.dtype)
    dg.bf16_gemm_nt(a,b,d,c=bias)
    assert torch.equal(d,bias.expand_as(d))
    before = d[:1].clone()
    dg.bf16_gemm_nt(a[:1],b,d[:1],c=d[:1])
    assert torch.equal(d[:1],before)
    with pytest.raises(RuntimeError):
        dg.bf16_gemm_nt(a,b,d,c=d[1:2])


def test_bf16_empty_columns():
    a = torch.empty((3,32), device="cuda", dtype=torch.bfloat16)
    dg.bf16_gemm_nt(a, a.new_empty((0,32)), a.new_empty((3,0)), c=a.new_empty((1,0)))


def test_raw_default_recipe_and_inplace_fp32():
    # The default FP32 scale recipe is per A row and per 128 B rows/columns.
    m, n, k = 3, 19, 256
    a = torch.randn(m,k,device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(n,k,device="cuda").to(torch.float8_e4m3fn)
    sa = torch.rand(m,2,device="cuda") + 0.25
    sb = torch.rand(1,2,device="cuda") + 0.25
    # Keep the reference independent of device BLAS and its TF32/FP32 math mode.
    x = a.float().cpu().double()
    w = b.float().cpu().double()
    d = torch.empty(m,n,device="cuda")
    def check_dot(lhs, rhs, bias=None):
        expected = lhs @ rhs.T
        if bias is not None:
            expected += bias.cpu().double()
        error = (d.cpu().double() - expected).abs()
        # Normalize by dot-product magnitudes to cover cancellation near zero.
        assert torch.all(error <= 1e-4 * (lhs.abs() @ rhs.abs().T) + 2e-6)
        assert error.norm() < 2e-4 * expected.norm()

    dg.fp8_fp4_gemm_nt((a,sa),(b,sb),d)
    check_dot(x*sa.cpu().double().repeat_interleave(128,1), w*sb.cpu().double().repeat_interleave(128,1))
    before = d.clone()
    dg.fp8_fp4_gemm_nt((a,sa),(b,sb),d,c=d)
    assert torch.equal(d,before+before)
    with pytest.raises(RuntimeError):
        dg.fp8_fp4_gemm_nt((a,sa),(b,sb),d,c=d[:1])

    bias = torch.randn(1,n,device="cuda")
    dg.fp8_gemm_nt((a,sa),(b,sb),d,c=bias)
    assert torch.equal(d,before+bias)
    sb = torch.rand(n,1,device="cuda")
    dg.fp8_gemm_nt((a,sa[:,:1]),(b,sb),d,c=bias)
    check_dot(x*sa[:,:1].cpu().double(), w*sb.cpu().double(), bias)


@pytest.mark.parametrize("m", [1, 65])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bias_cancels_before_rounding(m, dtype):
    # Odd N exercises the predicated fragment store. 256.25 would round to
    # 256 if the GEMM converted its result before applying the column bias.
    a = torch.zeros(m,128,device="cuda",dtype=torch.bfloat16)
    b = torch.zeros(97,128,device="cuda",dtype=torch.bfloat16)
    a[:,0] = 1
    a[:,1] = (1+torch.arange(m, device="cuda")%2).bfloat16()
    b[:,0] = 256
    b[:,1] = (1+torch.arange(97, device="cuda")%3).float()*.25
    bias = torch.full((1,97),-256,device="cuda",dtype=dtype)
    d = torch.empty(m,97,device="cuda",dtype=dtype)
    dg.bf16_gemm_nt(a,b,d,c=bias)
    assert torch.equal(d,(a[:,1:2].float()*b[:,1].float()).to(dtype))
    assert torch.all(bias == -256)


@pytest.mark.parametrize("kind,n,k,a4,b4", SHAPES[1:])
def test_partial_tile_after_full_tiles(kind,n,k,a4,b4):
    torch.backends.cuda.matmul.allow_tf32 = False
    make_case(kind,65,n,k,a4,b4)[2]()


@pytest.mark.parametrize("exponent,value", [(73,2.**-9),(166,448.)])
def test_scaled_product_fp32_range_boundaries(exponent,value):
    m,n,k = 64,64,256
    # A single nonzero product tests the smallest normal FP32 result.
    # Repeated maximal products exercise the other end without cancellation.
    count = 1 if exponent == 73 else k
    data = torch.zeros(m,k,device="cuda")
    data[:,:count] = value
    q = data.to(torch.float8_e4m3fn)
    word = (0x01010101*exponent + 2**31) % 2**32 - 2**31
    scales = torch.empty_strided((m,k//128),(1,m),device="cuda",dtype=torch.int32).fill_(word)
    out = torch.empty(m,n,device="cuda",dtype=torch.float32)
    dg.fp8_fp4_gemm_nt((q,scales),(q,scales),out,recipe=(1,1,32))
    expected = count * (value * 2.**(exponent-127))**2
    torch.testing.assert_close(out,torch.full_like(out,expected),atol=0,rtol=0)


@pytest.mark.parametrize("m,offset", [(1,0), (2,0), (65,0), (17,1)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_normalize_rounded_residual(m, offset, with_bias):
    n, k = 1024, 1024 if with_bias else 2816
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(m,k,**opts)
    b = torch.zeros(n,k,**opts)
    a[:,:2] = 1
    b[:,0] = 256
    b[:,1] = (torch.arange(n,device="cuda")%4+1)*.25
    gamma = torch.ones(n,**opts)
    # A nonzero storage offset keeps the view contiguous but disables BF16x4 loads.
    residual = torch.empty(m*n+offset,**opts)[offset:].view(m,n)
    out = torch.empty_like(residual)
    if with_bias:
        residual.fill_(.5)
        bias = torch.full((n,),-256,**opts)
        dg.experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024(a,b,bias,gamma,residual,out)
        expected = b[:,1].float()+.5
    else:
        residual.fill_(-256)
        dg.experimental.bf16_gemm_nt_with_add_norm_n1024_k2816(a,b,gamma,residual,out)
        expected = b[:,1].float()
    assert torch.equal(residual,expected.bfloat16().expand_as(residual))
    reference = expected*torch.rsqrt(expected.square().mean()+1e-6)
    torch.testing.assert_close(out,reference.bfloat16().expand_as(out),rtol=.008,atol=0)


def test_segmented_rejects_tight_pitch():
    a, _ = packed_operand(3,256,False)
    b, _ = packed_operand(19,256,False)
    d = torch.empty((3,19),device="cuda",dtype=torch.bfloat16)
    with pytest.raises(RuntimeError,match="segmented layout"):
        dg.experimental.fp8_gemm_nt_segmented_k256((a[0].view(3,1,256),a[1]),b,d)


@pytest.mark.parametrize("a4,b4", [(False,False),(False,True),(True,True)])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16,torch.float32])
@pytest.mark.parametrize("m,k", [(1,512),(31,2048),(40,5120),(61,5120),
                                (65,256),(65,2048),(96,5120),(513,256)])
def test_packed_scaled_cancellation_and_extreme_rows(a4,b4,out_dtype,m,k):
    # Two nonzero K groups contribute 256 and 0.25. Converting the
    # projection to BF16 before adding bias would lose the entire answer.
    # M31/N1152/K2048 enters the long-K AIU path. M40/N7168/K5120 checks
    # the three-row-tile reuse crossover; M61/N5120/K5120 checks preparation.
    # M65/96 exercises the native FP4 row-tail and three-tile B-panel reuse;
    # other cases cover decode and the existing large-M preparation path.
    n = (7168 if m in (40,96) else 5120 if m == 61 else
         2560 if m == 65 and k == 2048 else 1152 if m == 31 else 128)
    def operand(rows, fp4):
        if fp4:
            data = torch.zeros(rows,k//2,dtype=torch.int8,device="cuda")
            data[:,0],data[:,16] = 2,1
        else:
            data = torch.zeros(rows,k,device="cuda")
            data[:,0],data[:,32] = 1,.5
            data = data.to(torch.float8_e4m3fn)
        return data
    def pack(exponents):
        rows = exponents.size(0)
        out = torch.empty_strided((rows,k//128),(1,((rows+3)//4)*4),device="cuda",dtype=torch.int32)
        words = exponents[:,::4].clone()
        for offset in (1,2,3):
            words |= exponents[:,offset::4] << (8*offset)
        return out.copy_(words)
    a,b = operand(m,a4),operand(n,b4)
    ea = torch.full((m,k//32),127,device="cuda",dtype=torch.int32)
    eb = torch.full((n,k//32),127,device="cuda",dtype=torch.int32)
    ea[:,0] = 135
    bias = torch.full((1,n),-256,device="cuda",dtype=out_dtype)
    out = torch.empty((m,n),device="cuda",dtype=out_dtype)
    def run():
        dg.fp8_fp4_gemm_nt((a,pack(ea)),(b,pack(eb)),out,c=bias,recipe=(1,1,32))
    run()
    assert torch.all(out == .25)
    # The last row and one column require the full scale range. The other
    # rows/columns keep the exact cancellation result, including the tail.
    ea[-1,0],eb[-1,0] = 247,7
    ea[-1,2] = 255
    run()
    assert torch.isnan(out[-1]).all()
    assert torch.all(out[:-1,:-1] == .25)
    assert torch.all(out[:-1,-1] == torch.tensor(-255.75,device="cuda",dtype=out_dtype))


@pytest.mark.parametrize("exponent", [73,127,166,177])
def test_all_e4m3_codes_with_power_of_two_scale(exponent):
    # An identity column isolates every E4M3 code, including subnormals,
    # negative zero and NaN. Each row exercises the BF16 preparation path.
    m,n,k = 256,64,256
    raw = torch.zeros(m,k,dtype=torch.uint8,device="cuda")
    raw[:,0] = torch.arange(m,dtype=torch.int32,device="cuda").byte()
    a = raw.view(torch.float8_e4m3fn)
    b = torch.zeros(n,k,device="cuda")
    b[:,0] = 1
    b = b.to(a.dtype)
    def scales(rows,e):
        word = (0x01010101*e + 2**31) % 2**32 - 2**31
        return torch.empty_strided((rows,k//128),(1,rows),device="cuda",dtype=torch.int32).fill_(word)
    out = torch.empty(m,n,device="cuda",dtype=torch.float32)
    dg.fp8_fp4_gemm_nt((a,scales(m,exponent)),(b,scales(n,127)),out,recipe=(1,1,32))
    ref = (a[:,0].float() * 2.**(exponent-127)).view(-1,1).expand_as(out)
    torch.testing.assert_close(out,ref,equal_nan=True,atol=0,rtol=0)


@pytest.mark.parametrize("a4,b4", [(False,False),(False,True),(True,True)])
@pytest.mark.parametrize("m,k", [(1,3072),(64,256),(64,3072)])
def test_format_and_k_dependent_scale_limits(a4,b4,m,k):
    n = 64
    def operand(rows, fp4, small):
        value = (.5 if fp4 else 2.**-9) if small else (6. if fp4 else 448.)
        exponent = (-62 if fp4 else -54) if small else (127-(k-1).bit_length())//2-(3 if fp4 else 9)
        word = (0x01010101*(exponent+127) + 2**31) % 2**32 - 2**31
        sf = torch.empty_strided((rows,k//128),(1,max(4,rows)),dtype=torch.int32,device="cuda").fill_(word)
        if fp4:
            data = torch.zeros(rows,k//2,dtype=torch.int8,device="cuda")
            if small:
                data[:,0] = 1    # First low nibble is +0.5.
            else:
                data.fill_(0x77)  # Both nibbles are +6.
        else:
            data = torch.zeros(rows,k,device="cuda")
            data[:,:1 if small else k] = value
            data = data.to(torch.float8_e4m3fn)
        return (data,sf), value*2.**exponent

    for small in (True,False):
        a, av = operand(m,a4,small)
        b, bv = operand(n,b4,small)
        out = torch.empty(m,n,dtype=torch.bfloat16,device="cuda")
        dg.fp8_fp4_gemm_nt(a,b,out,recipe=(1,1,32))
        ref = torch.full_like(out,av*bv*(1 if small else k))
        torch.testing.assert_close(out,ref,atol=0,rtol=0)


@pytest.mark.parametrize("m,exponent", [(1,31),(64,31),(64,40),(65,48)])
def test_fp4_large_leading_term_with_opposite_sign_tail(m,exponent):
    n,k = 64,3072
    a = torch.full((m,k//2),0x22,dtype=torch.int8,device="cuda")  # +1, +1
    b = torch.full((n,k//2),-86,dtype=torch.int8,device="cuda")   # -1, -1
    b[:,:16] = 0
    b[:,0] = 2
    def scales(rows):
        return torch.empty_strided((rows,k//128),(1,(rows+3)//4*4),dtype=torch.int32,device="cuda").fill_(0x7f7f7f7f)
    sa,sb = scales(m),scales(n)
    sa[:,0] = 0x7f7f7f00 | (127+exponent)
    out = torch.empty(m,n,dtype=torch.bfloat16,device="cuda")
    dg.fp8_fp4_gemm_nt((a,sa),(b,sb),out,recipe=(1,1,32))
    expected = torch.full_like(out,2.**exponent-(k-32))
    torch.testing.assert_close(out,expected,rtol=0,atol=0)


@pytest.mark.parametrize("m,offset", [(1,2),(64,8)])
def test_packed_fp4_unaligned_storage(m,offset):
    torch.manual_seed(23)
    n,k = 128,512
    (a,sa),x = packed_operand(m,k,True)
    (b,sb),w = packed_operand(n,k,True)
    def shifted(t):
        storage = torch.empty(t.numel()+offset,dtype=t.dtype,device=t.device)
        return storage[offset:].view_as(t).copy_(t)
    out = torch.empty(m,n,device="cuda",dtype=torch.bfloat16)
    dg.fp8_fp4_gemm_nt((shifted(a),sa),(shifted(b),sb),out,recipe=(1,1,32))
    torch.testing.assert_close(out,(x@w.T).bfloat16(),rtol=0.008,atol=0.03125)


@pytest.mark.parametrize("rows,offset", [(72, 0), (72, 2), (66, 0), (65, 0), (66, 1)])
def test_mn_bf16_transpose_tail_and_storage_offset(rows, offset):
    torch.manual_seed(518)
    k, n = 96, 128
    storage = torch.empty(k * rows + offset, device="cuda", dtype=torch.bfloat16)
    a = storage[offset:].view(k, rows).t()
    a.copy_(torch.randint(-4, 5, a.shape, device="cuda"))
    b = torch.randint(-4, 5, (k, n), device="cuda").bfloat16().t()
    bias = torch.arange(n, device="cuda", dtype=torch.float32).view(1, n)
    out = torch.empty(rows, n, device="cuda")
    dg.bf16_gemm_nt(a, b, out, c=bias)
    expected = a.cpu().float() @ b.cpu().float().t() + bias.cpu()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows,offset", [(64,0),(65,0),(64,1)])
def test_mn_fp8_word_and_byte_layouts(rows, offset):
    torch.manual_seed(517)
    k, n = 96, 128
    storage = torch.empty(k * rows + offset, device="cuda", dtype=torch.float8_e4m3fn)
    data = storage[offset:].view(k, rows)
    data.copy_(torch.randint(-4, 5, (k, rows), device="cuda"))
    a = data.T
    b = torch.randint(-4, 5, (n, k), device="cuda").to(torch.float8_e4m3fn)
    sa = torch.ones(rows, k // 32, device="cuda")
    sb = torch.ones(n, k // 32, device="cuda")
    bias = torch.arange(n, device="cuda", dtype=torch.float32).view(1, n)
    out = torch.empty(rows, n, device="cuda")
    dg.fp8_fp4_gemm_nt((a, sa), (b, sb), out, c=bias, recipe=(1, 1, 32))
    expected = a.cpu().float() @ b.cpu().float().T + bias.cpu()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("k", [32,96,576])
def test_raw_float_scale_repair_and_mn_fp4(k):
    m,n=65,130
    torch.manual_seed(173)
    # Integer E4M3 times half-integer E2M1 makes each unscaled K32 dot exact.
    # This isolates nibble addressing and repair from tensor MMA rounding.
    x=torch.randint(-4,5,(m,k),device="cuda").to(torch.float8_e4m3fn)
    # MN-major bytes: low and high nibbles encode a pair of output columns.
    codes=torch.randint(0,16,(n,k),device="cuda",dtype=torch.uint8)
    w=(codes[::2] | codes[1::2]<<4).T.contiguous().T.view(torch.int8)
    lut=torch.tensor([0,.5,1,1.5,2,3,4,6],device="cuda")
    values=lut[(codes&7).long()]*torch.where(codes<8,1.,-1.)
    sa=torch.ones(m,(k+127)//128,device="cuda")
    sb=torch.ones(n,k//32,device="cuda")
    sa[-1,0]=.7
    sb[1,-1]=-.3
    bias=torch.randn(1,n,device="cuda")
    for width in (128,130):
        # Keep the transpose dense, including a partial 64-row/64-column tile.
        b=w[:width//2].T.contiguous().T
        out=torch.empty(m,width,device="cuda")
        dg.fp8_fp4_gemm_nt((x,sa),(b,sb[:width]),out,c=bias[:,:width].contiguous(),
                           recipe_a=(1,128),recipe_b=(1,32))
        a_ref=x.cpu().double()*sa.cpu().double().repeat_interleave(128,1)[:,:k]
        b_ref=values[:width].cpu().double()*sb[:width].cpu().double().repeat_interleave(32,1)
        ref=a_ref@b_ref.T+bias[:,:width].cpu().double()
        torch.testing.assert_close(out.cpu().double(),ref,rtol=2e-4,atol=5e-4)


def benchmark():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m",nargs="+",type=int,default=[1,128,512])
    parser.add_argument("--warmup",type=int,default=5)
    parser.add_argument("--samples",type=int,default=21)
    parser.add_argument("--profile-case", type=int, choices=range(len(SHAPES)),
                        help="Capture one SHAPES entry at one M with the device profiler")
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.profile_case is not None:
        if len(args.m) != 1:
            parser.error("--profile-case requires exactly one --m")
        kind,n,k,a4,b4 = SHAPES[args.profile_case]
        run,reset,check,_ = make_case(kind,args.m[0],n,k,a4,b4)
        check()
        for _ in range(args.warmup):
            reset()
            run()
        reset()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            run()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["op","precision","m","n","k","median_us","min_us","tflops","logical_GBs","logical_bytes"])
    for kind,n,k,a4,b4 in SHAPES:
        for m in args.m:
            run,reset,check,nbytes = make_case(kind,m,n,k,a4,b4)
            check()
            for _ in range(args.warmup):
                reset()
                run()
            torch.cuda.synchronize()
            # Reset is enqueued before the start event on the same stream.
            samples = []
            for _ in range(args.samples):
                start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                reset()
                start.record()
                run()
                end.record()
                samples.append((start,end))
            torch.cuda.synchronize()
            us = [s.elapsed_time(e)*1000 for s,e in samples]
            t = statistics.median(us)
            precision = ("fp4x4" if a4 else "fp8x4" if b4 else "fp8x8") if kind in ("raw_scaled_gemm","segmented_k256") else "bf16"
            writer.writerow([kind,precision,m,n,k,t,min(us),2*m*n*k/t/1e6,nbytes/t/1e3,nbytes])
            sys.stdout.flush()


if __name__ == "__main__":
    benchmark()
