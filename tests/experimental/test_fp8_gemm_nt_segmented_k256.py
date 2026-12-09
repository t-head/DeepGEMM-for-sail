import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import make_case, packed_operand


SHAPES = [
    ('segmented_k256', 5120, 3072, False, False),
]


@pytest.mark.parametrize("m",[1,17])
@pytest.mark.parametrize("kind,n,k,a4,b4",SHAPES)
def test_contract(kind,n,k,a4,b4,m):
    torch.backends.cuda.matmul.allow_tf32 = False
    make_case(kind,m,n,k,a4,b4)[2]()


@pytest.mark.parametrize("kind,n,k,a4,b4", SHAPES)
def test_partial_tile_after_full_tiles(kind,n,k,a4,b4):
    torch.backends.cuda.matmul.allow_tf32 = False
    make_case(kind,65,n,k,a4,b4)[2]()


@pytest.mark.parametrize("m,n,k", [
    (2,5120,3072), (16,14080,6144),
    (33,25600,6144), (40,25600,6144), (48,25600,6144),
])
def test_segmented_k256_full_panel(m,n,k):
    torch.backends.cuda.matmul.allow_tf32 = False
    make_case("segmented_k256",m,n,k,exact_segmented=m<=16)[2]()


def test_segmented_rejects_tight_pitch():
    a, _ = packed_operand(3,256,False)
    b, _ = packed_operand(19,256,False)
    d = torch.empty((3,19),device="cuda",dtype=torch.bfloat16)
    with pytest.raises(RuntimeError,match="segmented layout"):
        dg.experimental.fp8_gemm_nt_segmented_k256((a[0].view(3,1,256),a[1]),b,d)
