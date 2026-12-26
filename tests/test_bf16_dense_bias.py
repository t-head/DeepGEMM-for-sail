import json
import math

import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import check_row_bias, make_bias_inputs
from utils import gemm_call_with_sms, is_ppu1v5_device


def _single_kernel(tmp_path, call):
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    trace = tmp_path / "bias_trace.json"
    prof.export_chrome_trace(str(trace))
    kernels = [event for event in json.loads(trace.read_text())["traceEvents"] if event.get("cat") == "kernel"]
    assert len(kernels) == 1, [event["name"] for event in kernels]
    return kernels[0]


@pytest.mark.skipif(not is_ppu1v5_device(), reason="requires M890")
class TestBiasLaunches:
    @pytest.mark.parametrize("layout", ["nt", "nn", "tn", "tt"])
    @pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
    def test_fused_parameter_bias(self, tmp_path, layout, mode):
        m, n, k = 259, 263, 288
        a, b = make_bias_inputs(m, n, k, layout)
        bias = torch.nn.Parameter(a.new_ones((n,)))
        d = a.new_empty((m * n + 1,))[1:].view(m, n).detach()
        gemm = getattr(dg, f"bf16_gemm_{layout}")
        with mode():
            c = bias.view(1, n)
            assert c.requires_grad
            gemm(a, b, d, c=c)
            kernel = _single_kernel(tmp_path, lambda: gemm(a, b, d, c=c))
        assert "_bias" in kernel["name"], kernel["name"]

    @pytest.mark.parametrize("layout", ["nn", "tn", "tt"])
    @pytest.mark.parametrize("m,n,k", [(1, 97, 128), (97, 1, 128), (2, 97, 128),
                                       (0, 97, 128), (3, 0, 128), (3, 97, 0)])
    def test_transposed_bias_boundaries(self, layout, m, n, k):
        # A singleton axis can make a packed transpose contiguous again.
        gemm = getattr(dg, f"bf16_gemm_{layout}")
        a, b = make_bias_inputs(m, n, k, layout)
        a.fill_(1)
        b.fill_(1)
        bias = torch.arange(1, n + 1, device=a.device, dtype=a.dtype).view(1, n)
        original = bias.clone()
        d = a.new_full((m, n), -1.)
        version = d._version
        gemm(a, b, d, c=bias)
        assert torch.equal(d, (original + k).expand_as(d))
        assert torch.equal(bias, original)
        assert d._version == version + int(m > 0 and n > 0)
        if m == 1:
            # Same shape as bias, but exact C=D must accumulate in place.
            gemm(a, b, d, c=d)
            assert torch.equal(d, (original + k) + k)

    @pytest.mark.parametrize("layout", ["nt", "nn", "tn", "tt"])
    @torch.no_grad()
    def test_inference_output_write_guard(self, layout):
        m, n, k = 259, 263, 288
        gemm = getattr(dg, f"bf16_gemm_{layout}")
        a, b = make_bias_inputs(m, n, k, layout)
        c = torch.nn.Parameter(a.new_ones((n,))).view(1, n)
        expected = a.new_full((m, n), -3.)
        with torch.inference_mode():
            d = expected.clone()
            negative_alias = torch._neg_view(d)
        a0, b0 = make_bias_inputs(m, n, 0, layout)
        for budget in (0, 4):
            for lhs, rhs in ((a, b), (a0, b0)):
                with pytest.raises(RuntimeError, match="inference tensor"):
                    gemm_call_with_sms({"num_sms": budget}, lambda: gemm(lhs, rhs, d, c=c))
                torch.testing.assert_close(d, expected, atol=0, rtol=0)
        gemm(a0, b0, d, c=d)
        gemm(a[:, :0] if layout[0] == "t" else a[:0], b, d[:0], c=c)
        with pytest.raises(RuntimeError, match="inference tensor"):
            gemm(a0, b0, d, c=negative_alias)
        previous = dg.get_compile_mode()
        try:
            dg.set_compile_mode(1)
            gemm(a, b, d, c=c)
        finally:
            dg.set_compile_mode(previous)
        torch.testing.assert_close(d, expected, atol=0, rtol=0)

    @torch.no_grad()
    def test_empty_k_cu_limit(self, tmp_path):
        m, n = 259, 263
        a, b = make_bias_inputs(m, n, 0, "nt")
        c = torch.nn.Parameter(a.new_ones((n,))).view(1, n)
        d = a.new_empty((m * n + 1,))[1:].view(m, n).detach()

        def launch():
            gemm_call_with_sms({"num_sms": 4}, lambda: dg.bf16_gemm_nt(a, b, d, c=c))

        launch()
        d.fill_(-3.)
        kernel = _single_kernel(tmp_path, launch)
        assert 0 < math.prod(kernel["args"]["grid"]) <= 4, kernel
        torch.testing.assert_close(d, c.expand_as(d), atol=0, rtol=0)

    def test_expanded_bias_replay(self):
        import os
        import re
        import subprocess
        import sys

        # Profiling is enabled at process startup. Capture a single expanded-C call.
        runner = os.path.join(os.path.dirname(__file__), "run_deep_gemm.py")
        cmd = [sys.executable, runner, "--require_supported", "--format"]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        case = "DenseGemm,data_type:bf16_bf16_fp32,layout:nn,m:37,n:137,k:73,accumulate:separate,c_broadcast:1"
        log = subprocess.check_output([*cmd, case, "--disable_acc"], text=True, env=dict(env, PPU_LIB_SHOW_PARAMS="1"))
        records = re.findall(r"\[DeepGemm\] --format=(DenseFused,.*)", log)
        assert len(records) == 1, log
        record = records[0]
        assert "variant:dense_bf16_bias" in record and "layout:nn" in record and "fp32_out:1" in record
        log = subprocess.check_output([*cmd, record, "--benchmark"], text=True, env=env)
        for beta in (0, 1):
            assert f"beta={beta}, accumulate=bias: median=" in log, log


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
@pytest.mark.parametrize("m,n,k,fp32", [(37, 137, 73, False), (37, 137, 73, True),
                                        (192, 256, 1024, False), (2113, 2304, 1088, False)])
def test_transposed_row_bias(layout, m, n, k, fp32):
    """Cover scalar tails, single-wave bias preload and a multi-tile ring."""
    check_row_bias(m, n, k, fp32, layout=layout)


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
