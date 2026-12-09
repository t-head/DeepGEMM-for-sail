import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import check_row_bias


@pytest.mark.parametrize("m", [1, 17])
def test_contract(m):
    check_row_bias(m, 1024, 1024)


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


@pytest.mark.parametrize("m", [1, 2, 65])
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


@pytest.mark.parametrize("k", [0, 128])
@pytest.mark.parametrize("n", [1, 97])
def test_bias_and_matrix_c_addressing(k, n):
    # M=2 takes the separate bias epilogue. Give the source nonzero offsets and
    # distinct values so row/column addressing and accidental writes are visible.
    m = 2
    a = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.ones(n, k, device="cuda", dtype=torch.bfloat16)
    d = torch.empty(m, n, device="cuda", dtype=torch.float32)
    storage = torch.arange(m * (n + 2), device="cuda", dtype=d.dtype).view(m, n + 2)
    matrix = storage[:, 1:n + 1]
    for c in (matrix[:1], matrix):
        dg.bf16_gemm_nt(a, b, d, c=c)
        torch.testing.assert_close(d, torch.zeros_like(d) + k + c, rtol=0, atol=0)
    d.copy_(matrix)
    dg.bf16_gemm_nt(a, b, d, c=d)
    torch.testing.assert_close(d, matrix + k, rtol=0, atol=0)


@pytest.mark.parametrize("operand", ["lhs", "rhs"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_nt_requires_contiguous_inputs(operand, with_bias):
    a = torch.empty(8, 8, device="cuda", dtype=torch.bfloat16)
    b = torch.empty_like(a)
    out = torch.empty_like(a)
    c = out.new_empty((1, 8)) if with_bias else None
    with pytest.raises(RuntimeError, match=f"{operand} must be contiguous"):
        dg.bf16_gemm_nt(a.t() if operand == "lhs" else a, b.t() if operand == "rhs" else b, out, c=c)


@pytest.mark.parametrize("layout", ["nn", "tn", "tt"])
def test_row_bias_requires_nt(layout):
    a = torch.empty(8, 8, device="cuda", dtype=torch.bfloat16)
    b = torch.empty_like(a)
    out = torch.empty_like(a)
    with pytest.raises(RuntimeError, match=f"BF16 {layout.upper()} layout is not supported"):
        getattr(dg, f"bf16_gemm_{layout}")(a, b, out, c=out.new_empty((1, 8)))
