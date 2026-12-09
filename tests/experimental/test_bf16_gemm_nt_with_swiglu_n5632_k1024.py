import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import make_case


SHAPES = [
    ('swiglu', 5632, 1024, False, False),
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
