import torch
import deep_gemm as dg


def check_row_bias(m, n, k, fp32=False, *, check_accuracy=True):
    """Runs BF16 NT GEMM with a column-wise bias broadcast across output rows.

    Args:
        m: Number of output rows.
        n: Number of output columns and values in the bias row.
        k: Logical reduction length in elements.
        fp32: Whether to use FP32 output instead of BF16.
        check_accuracy: Whether to compare the device output with the reference.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(m, n, device="cuda", dtype=torch.float32 if fp32 else torch.bfloat16)
    bias = torch.randn(1, n, device="cuda", dtype=out.dtype)
    dg.bf16_gemm_nt(a, b, out, c=bias)
    if not check_accuracy:
        return
    expected = (a.float() @ b.float().T + bias.float()).to(out.dtype).float()
    actual = out.float()
    error = (actual - expected).square().sum() / (actual.square() + expected.square()).sum().clamp_min(1e-20)
    assert error.item() < 1e-5, (m, n, k, error.item())


def check_case(kind, m, n, k, a4=False, b4=False, fp32=False, with_c=True, *, check_accuracy=True):
    """Runs one dense operator case and optionally checks its output and side
    effects.

    Args:
        kind: Operator variant selected by the case list.
        m: Number of output rows.
        n: Number of columns in the projection (rows of the weight matrix).
        k: Logical reduction length in elements.
        a4: Whether A uses packed E2M1 instead of E4M3.
        b4: Whether B uses packed E2M1 instead of E4M3.
        fp32: Whether to use FP32 output instead of BF16.
        with_c: Whether to supply the optional row addend for the raw GEMM case.
        check_accuracy: Whether to compare the device output with the reference.
    """
    if kind == "dense_bf16_bias":
        return check_row_bias(m, n, k, fp32, check_accuracy=check_accuracy)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    size_n = n // 2 if kind == "swiglu" else n
    out = torch.empty(m, size_n, device="cuda", dtype=torch.float32 if fp32 else torch.bfloat16)
    bias = torch.randn(1, n, device="cuda", dtype=out.dtype)
    a = torch.randn(m, k, **opts)
    b = torch.randn(n, k, **opts)
    z = a.float() @ b.float().T
    if kind == "swiglu":
        run = lambda: dg.experimental.bf16_gemm_nt_with_swiglu(a, b, out)
        g, u = z.chunk(2, dim=1)
        ref = torch.nn.functional.silu(g) * u
    else:
        assert kind in ("add_norm", "bias_add_norm")
        residual = torch.randn_like(out)
        gamma = torch.randn(n, **opts)
        if kind == "add_norm":
            run = lambda: dg.experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, out)
        else:
            run = lambda: dg.experimental.bf16_gemm_nt_with_bias_add_norm(a, b, bias[0], gamma, residual, out)
            z += bias.float()
        r = (z + residual.float()).bfloat16()
        ref = r.float() * torch.rsqrt(r.float().square().mean(-1, keepdim=True) + 1e-6) * gamma.float()

    run()
    if not check_accuracy:
        return

    def compare(actual, target):
        """Checks the normalized squared error after rounding the reference to the
        output dtype.

        Args:
            actual: Device result to compare.
            target: Reference tensor before conversion to the output dtype.
        """
        target = target.to(actual.dtype).float()
        actual = actual.float()
        error = (actual - target).square().sum() / (actual.square() + target.square()).sum().clamp_min(1e-20)
        assert error.item() < 1e-5, (kind, m, n, k, error.item())

    compare(out, ref)
    if kind in ("add_norm", "bias_add_norm"):
        compare(residual, r)


def run_checkin(fields, *, check_accuracy=True):
    """Runs the dense GEMM case described by a parsed case-list entry.

    Args:
        fields: Case-list mapping containing the variant, dimensions, and operator
            flags.
        check_accuracy: Whether to compare the device output with the reference.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    check_case(fields["variant"], int(fields["m"]), int(fields["n"]), int(fields["k"]),
               bool(int(fields.get("a4", 0))), bool(int(fields.get("b4", 0))),
               bool(int(fields.get("fp32_out", 0))), bool(int(fields.get("with_c", 1))), check_accuracy=check_accuracy)


def check_norm_graph_replay(with_bias):
    """Checks that captured AddNorm reads new values from the same buffers."""
    n, k, m = 1024, 1024 if with_bias else 2816, 65
    options = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(m, k, **options)
    b = torch.zeros(n, k, **options)
    bias = torch.empty(n, **options)
    gamma = torch.empty(n, **options)
    residual = torch.zeros(m, n, **options)
    out = torch.empty_like(residual)
    column = torch.arange(n, device=a.device) % 7

    def call():
        if with_bias:
            dg.experimental.bf16_gemm_nt_with_bias_add_norm(a, b, bias, gamma, residual, out)
        else:
            dg.experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, out)

    gamma.fill_(1)
    bias.zero_()
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for value in (1, 2):
        a[:, 0].fill_(value)
        b[:, 0].copy_(column + value)
        residual.copy_(column - 2 * value)
        gamma.copy_((column + value) / 8)
        bias.copy_(column * value)
        expected = a[:, :1].float() * b[:, 0].float() + residual.float()
        if with_bias:
            expected = expected + bias.float()
        expected = expected.bfloat16()
        x = expected.float()
        reference = (x * gamma.float() * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-6)).bfloat16()
        graph.replay()
        assert torch.equal(residual, expected)
        torch.testing.assert_close(out, reference, rtol=.008, atol=0)
        assert torch.equal(bias, (column * value).bfloat16())
        assert torch.equal(gamma, ((column + value) / 8).bfloat16())
