import torch
import deep_gemm as dg
from deep_gemm.testing import calc_diff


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


def check_add_norm(m, n, k, *, check_accuracy=True):
    """Check the in-place residual and the normalized output of a BF16 projection."""
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.randn(m, k, **opts)
    b = torch.randn(n, k, **opts)
    gamma = torch.randn(n, **opts)
    residual = torch.randn(m, n, **opts)
    out = torch.empty_like(residual)

    # The kernel updates residual in place. Compute the reference before the call.
    if check_accuracy:
        torch.backends.cuda.matmul.allow_tf32 = False
        projection = a.float() @ b.float().T
        updated = (projection + residual.float()).bfloat16()
        x = updated.float()
        expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * gamma.float()

    dg.experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, out)
    if check_accuracy:
        assert calc_diff(residual, updated) < 1e-5
        assert calc_diff(out, expected.bfloat16()) < 1e-5


def check_rounded_residual(m, offset):
    """Checks both the updated BF16 residual and RMSNorm of that rounded value.

    Args:
        m: Number of output rows.
        offset: Storage offset in elements used to exercise alignment.
    """
    n, k = 1024, 2816
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(m, k, **opts)
    b = torch.zeros(n, k, **opts)
    a[:, :2] = 1
    b[:, 0] = 256
    b[:, 1] = (torch.arange(n, device="cuda") % 4 + 1) * .25
    gamma = torch.ones(n, **opts)
    # An offset of one element keeps the view contiguous but misaligns BF16x4 loads.
    residual = torch.empty(m * n + offset, **opts)[offset:].view(m, n)
    out = torch.empty_like(residual)
    residual.fill_(-256)
    versions = residual._version, out._version
    dg.experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, out)
    expected = b[:, 1].float()
    assert (residual._version, out._version) == (versions[0] + 1, versions[1] + 1)
    assert torch.equal(residual, expected.bfloat16().expand_as(residual))
    reference = expected * torch.rsqrt(expected.square().mean() + 1e-6)
    torch.testing.assert_close(out, reference.bfloat16().expand_as(out), rtol=.008, atol=0)


def check_norm_graph_replay():
    """Checks that captured AddNorm reads new values from the same buffers."""
    n, k, m = 1024, 2816, 65
    options = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(m, k, **options)
    b = torch.zeros(n, k, **options)
    gamma = torch.empty(n, **options)
    residual = torch.zeros(m, n, **options)
    out = torch.empty_like(residual)
    column = torch.arange(n, device=a.device) % 7

    def call():
        dg.experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, out)

    gamma.fill_(1)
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
        expected = a[:, :1].float() * b[:, 0].float()
        expected = (expected + residual.float()).bfloat16()
        x = expected.float()
        reference = (x * gamma.float() * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-6)).bfloat16()
        graph.replay()
        assert torch.equal(residual, expected)
        torch.testing.assert_close(out, reference, rtol=.008, atol=0)
        assert torch.equal(gamma, ((column + value) / 8).bfloat16())


def run_checkin(fields, *, check_accuracy=True):
    """Runs the dense GEMM case described by a parsed case-list entry.

    Args:
        fields: Case-list mapping containing the variant, dimensions, and operator
            flags.
        check_accuracy: Whether to compare the device output with the reference.
    """
    variant = fields["variant"]
    m, n, k = (int(fields[dim]) for dim in ("m", "n", "k"))
    if variant == "dense_bf16_bias":
        return check_row_bias(m, n, k, bool(int(fields.get("fp32_out", 0))), check_accuracy=check_accuracy)
    if variant == "add_norm":
        return check_add_norm(m, n, k, check_accuracy=check_accuracy)
    raise ValueError(f"Unknown DenseFused variant {variant!r}")
