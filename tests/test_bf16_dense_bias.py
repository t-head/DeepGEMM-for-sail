import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import check_row_bias


@pytest.mark.parametrize("m", [1, 17])
def test_contract(m):
    """Checks BF16 GEMM with the same row bias broadcast over all M rows.

    Args:
        m: Number of output rows.
    """
    check_row_bias(m, 1024, 1024)


@pytest.mark.parametrize("m,n,k", [(319, 576, 896), (141, 6144, 1024), (2113, 2304, 1088)])
def test_row_bias_pipeline(m, n, k):
    """Cover single-wave tiles and a ring that wraps between output tiles."""
    check_row_bias(m, n, k)


def test_bf16_alias_and_empty_k():
    """Checks empty-K bias broadcast, in-place accumulation, and rejection of
    partial aliasing.
    """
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
    """Checks that an empty output width accepts an empty broadcast bias."""
    a = torch.empty((3, 32), device="cuda", dtype=torch.bfloat16)
    dg.bf16_gemm_nt(a, a.new_empty((0, 32)), a.new_empty((3, 0)), c=a.new_empty((1, 0)))


@pytest.mark.parametrize("m,n,k", [(1, 97, 128), (2, 97, 128), (2, 513, 2048),
                                   (97, 1, 128), (65, 97, 128)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bias_cancels_before_rounding(m, n, k, dtype):
    """Checks that bias cancels the FP32 product before conversion to the output
    dtype.

    Args:
        m: Number of output rows.
        n: Number of columns in the projection (rows of the weight matrix).
        k: Logical reduction length in elements.
        dtype: Scalar type of the bias and output.
    """
    # The fractional product would be lost if converted before adding bias.
    a = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros(n, k, device="cuda", dtype=torch.bfloat16)
    a[:, 0] = 1
    a[:, 1] = (1 + torch.arange(m, device="cuda") % 2).bfloat16()
    b[:, 0] = 256 + 2 * (torch.arange(n, device="cuda") % 7)
    b[:, 1] = (1 + torch.arange(n, device="cuda") % 3).float() * .25
    # For N=1 a swapped GEMV must use bias[0] for every output row.
    storage = torch.full((n + m,), float("nan"), device="cuda", dtype=dtype)
    bias = storage[:n].view(1, n)
    bias.copy_(-b[:, 0])
    d = torch.empty(m, n, device="cuda", dtype=dtype)
    dg.bf16_gemm_nt(a, b, d, c=bias)
    assert torch.equal(d, (a[:, 1:2].float() * b[:, 1].float()).to(dtype))
    assert torch.equal(bias[0], -b[:, 0])


@pytest.mark.parametrize("k", [0, 128])
@pytest.mark.parametrize("n", [1, 97])
def test_bias_and_matrix_c_addressing(k, n):
    """Checks broadcast, strided full-matrix, and in-place addends with exact-valued
    products.

    Args:
        k: Logical reduction length in elements.
        n: Number of columns in the projection (rows of the weight matrix).
    """
    # Nonzero offsets and distinct values expose incorrect row/column addressing.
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
def test_nt_rejects_nonpacked_inputs(operand, with_bias):
    """Checks that an input with gaps is rejected by BF16 NT GEMM.

    Args:
        operand: Which input to transpose, either "lhs" or "rhs".
        with_bias: Whether to supply a bias tensor.
    """
    a = torch.empty(8, 8, device="cuda", dtype=torch.bfloat16)
    b = torch.empty_like(a)
    out = torch.empty_like(a)
    c = out.new_empty((1, 8)) if with_bias else None
    with pytest.raises(RuntimeError, match=f"{operand} must be contiguous"):
        sliced = a.new_empty((8, 16))[:, ::2]
        dg.bf16_gemm_nt(sliced if operand == "lhs" else a, sliced if operand == "rhs" else b, out, c=c)


@pytest.mark.parametrize("layout", ["nn", "tn", "tt"])
def test_row_bias_requires_nt(layout):
    """Checks that the selected non-NT BF16 layout rejects a row bias.

    Args:
        layout: Transpose suffix of the BF16 entry point under test.
    """
    a = torch.empty(8, 8, device="cuda", dtype=torch.bfloat16)
    b = torch.empty_like(a)
    out = torch.empty_like(a)
    with pytest.raises(RuntimeError, match="row bias requires the NT entry point"):
        getattr(dg, f"bf16_gemm_{layout}")(a, b, out, c=out.new_empty((1, 8)))


VIT_WEIGHT_ROWS = (1024, 3072)
VIT_TOKEN_COUNTS = (1, 2, 16, 63, 64, 65, 127, 128, 129, 196, 576, 1024, 4096, 4097)
VIT_HIDDEN_SIZE = 1024


@pytest.mark.parametrize("n", VIT_WEIGHT_ROWS)
@pytest.mark.parametrize("m", VIT_TOKEN_COUNTS)
def test_vit_row_bias(m, n):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(282)
    a = torch.randn(m, VIT_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, VIT_HIDDEN_SIZE, device=a.device, dtype=a.dtype)
    bias = torch.linspace(-2, 2, n, device=a.device, dtype=a.dtype).view(1, n)
    original_bias = bias.clone()
    d = torch.empty(m, n, device=a.device, dtype=a.dtype)
    dg.bf16_gemm_nt(a, b, d, c=bias)
    expected = (a.float() @ b.float().T + original_bias.float()).bfloat16()
    assert torch.isfinite(d).all()
    assert dg.testing.calc_diff(d, expected) < 1e-3
    assert torch.equal(bias, original_bias)


@pytest.mark.parametrize("n", VIT_WEIGHT_ROWS)
@pytest.mark.parametrize("m", (1, 65))
def test_vit_exact_addend_semantics(m, n):
    a = torch.zeros(m, VIT_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros(n, VIT_HIDDEN_SIZE, device=a.device, dtype=a.dtype)
    bias = torch.linspace(-2, 2, n, device=a.device, dtype=a.dtype).view(1, n)
    d = torch.empty(m, n, device=a.device, dtype=a.dtype)
    f = bias.expand_as(d).contiguous().clone()
    dg.bf16_gemm_nt(a, b, d, c=bias)
    assert torch.equal(d, f)

    a[:, :2] = 1
    b[:, 0] = 1
    b[:, 1] = 2 ** -9
    bias.fill_(-1)
    expected = torch.full_like(d, 2 ** -9)
    dg.bf16_gemm_nt(a, b, d, c=bias)
    assert torch.equal(d, expected)
    assert torch.equal(bias, torch.full_like(bias, -1))

    f.fill_(-1)
    dg.bf16_gemm_nt(a, b, d, c=f)
    assert torch.equal(d, expected)
    d.copy_(f)
    dg.bf16_gemm_nt(a, b, d, c=d)
    assert torch.equal(d, expected)
    dg.bf16_gemm_nt(a, b, d)
    assert torch.equal(d, torch.ones_like(d))


@pytest.mark.parametrize("n", VIT_WEIGHT_ROWS)
def test_vit_graph_replay_updates_bias(n):
    m = 196
    a = torch.zeros(m, VIT_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros(n, VIT_HIDDEN_SIZE, device=a.device, dtype=a.dtype)
    bias = torch.zeros(1, n, device=a.device, dtype=a.dtype)
    d = torch.empty(m, n, device=a.device, dtype=a.dtype)
    dg.bf16_gemm_nt(a, b, d, c=bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dg.bf16_gemm_nt(a, b, d, c=bias)
    for value in (-2, 3):
        bias.fill_(value)
        graph.replay()
        assert torch.equal(d, torch.full_like(d, value))
        assert torch.equal(bias, torch.full_like(bias, value))

@pytest.mark.parametrize("layout", ["nn", "tn", "tt"])
def test_transposed_matrix_c(layout):
    """All transposed entry points retain full-matrix C accumulation."""
    a = torch.ones(64, 128, device="cuda", dtype=torch.bfloat16)
    b = torch.ones(96, 128, device="cuda", dtype=a.dtype)
    d = torch.full((64, 96), 3, device="cuda", dtype=a.dtype)
    getattr(dg, f"bf16_gemm_{layout}")(a.t().contiguous() if layout[0] == "t" else a,
                                      b.t().contiguous() if layout[1] == "n" else b, d, c=d)
    assert torch.equal(d, torch.full_like(d, 131))


@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("k", [0, 512])
def test_inference_output(expanded, k):
    """Reject writes to inference tensors before launching the row-bias kernel."""
    a = torch.zeros((128, k), device="cuda", dtype=torch.bfloat16)
    b = torch.zeros_like(a)
    bias = a.new_ones((1, 128))
    if expanded:
        bias = bias.expand(128, -1)
    with torch.inference_mode():
        d = a.new_zeros((128, 128))
    with pytest.raises(RuntimeError, match="inference tensor"):
        dg.bf16_gemm_nt(a, b, d, c=bias)
    assert not d.count_nonzero().item()
    with torch.inference_mode():
        dg.bf16_gemm_nt(a, b, d, c=bias)
    assert torch.equal(d, bias.expand_as(d))
