import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import make_case


SHAPES = [
    ('dense_bf16_bias', 1024, 1024, False, False),
]


@pytest.mark.parametrize("m", [1, 17])
@pytest.mark.parametrize("kind,n,k,a4,b4", SHAPES)
def test_contract(kind, n, k, a4, b4, m):
    torch.backends.cuda.matmul.allow_tf32 = False
    make_case(kind, m, n, k, a4, b4)[2]()


def test_bf16_alias_and_empty_k():
    a = torch.empty((3, 0), device="cuda", dtype=torch.bfloat16)
    b = a.new_empty((128, 0))
    bias = torch.randn((1, 128), device="cuda", dtype=torch.float32)
    d = torch.empty((3, 128), device="cuda", dtype=bias.dtype)
    dg.bf16_gemm_nt(a, b, d, c=bias)
    assert torch.equal(d, bias.expand_as(d))
    before = d[:1].clone()
    dg.bf16_gemm_nt(a[:1], b, d[:1], c=d[:1])
    assert torch.equal(d[:1], before)
    with pytest.raises(RuntimeError):
        dg.bf16_gemm_nt(a, b, d, c=d[1:2])


def test_bf16_empty_columns():
    a = torch.empty((3, 32), device="cuda", dtype=torch.bfloat16)
    dg.bf16_gemm_nt(a, a.new_empty((0, 32)), a.new_empty((3, 0)), c=a.new_empty((1, 0)))


@pytest.mark.parametrize("m", [1, 65])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bias_cancels_before_rounding(m, dtype):
    # Odd N exercises the predicated fragment store. 256.25 would round to
    # 256 if the GEMM converted its result before applying the column bias.
    a = torch.zeros(m, 128, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros(97, 128, device="cuda", dtype=torch.bfloat16)
    a[:, 0] = 1
    a[:, 1] = (1+torch.arange(m, device="cuda")%2).bfloat16()
    b[:, 0] = 256
    b[:, 1] = (1+torch.arange(97, device="cuda")%3).float()*.25
    bias = torch.full((1, 97), -256, device="cuda", dtype=dtype)
    d = torch.empty(m, 97, device="cuda", dtype=dtype)
    dg.bf16_gemm_nt(a, b, d, c=bias)
    assert torch.equal(d, (a[:, 1:2].float()*b[:, 1].float()).to(dtype))
    assert torch.all(bias == -256)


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
