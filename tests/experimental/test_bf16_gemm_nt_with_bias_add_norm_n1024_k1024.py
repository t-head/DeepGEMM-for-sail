import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import make_case


SHAPES = [
    ('bias_add_norm', 1024, 1024, False, False),
]


@pytest.mark.parametrize("m", [1, 17])
@pytest.mark.parametrize("kind,n,k,a4,b4", SHAPES)
def test_contract(kind, n, k, a4, b4, m):
    torch.backends.cuda.matmul.allow_tf32 = False
    make_case(kind, m, n, k, a4, b4)[2]()


@pytest.mark.parametrize("kind,n,k,a4,b4", SHAPES)
def test_partial_tile_after_full_tiles(kind, n, k, a4, b4):
    torch.backends.cuda.matmul.allow_tf32 = False
    make_case(kind, 65, n, k, a4, b4)[2]()


@pytest.mark.parametrize("m,offset", [(1, 0), (2, 0), (65, 0), (17, 1)])
@pytest.mark.parametrize("with_bias", [True])
def test_normalize_rounded_residual(m, offset, with_bias):
    n, k = 1024, 1024 if with_bias else 2816
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(m, k, **opts)
    b = torch.zeros(n, k, **opts)
    a[:, :2] = 1
    b[:, 0] = 256
    b[:, 1] = (torch.arange(n, device="cuda")%4+1)*.25
    gamma = torch.ones(n, **opts)
    # A nonzero storage offset keeps the view contiguous but disables BF16x4 loads.
    residual = torch.empty(m*n+offset, **opts)[offset:].view(m, n)
    out = torch.empty_like(residual)
    if with_bias:
        residual.fill_(.5)
        bias = torch.full((n,), -256, **opts)
        dg.experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024(a, b, bias, gamma, residual, out)
        expected = b[:, 1].float()+.5
    else:
        residual.fill_(-256)
        dg.experimental.bf16_gemm_nt_with_add_norm_n1024_k2816(a, b, gamma, residual, out)
        expected = b[:, 1].float()
    assert torch.equal(residual, expected.bfloat16().expand_as(residual))
    reference = expected*torch.rsqrt(expected.square().mean()+1e-6)
    torch.testing.assert_close(out, reference.bfloat16().expand_as(out), rtol=.008, atol=0)
