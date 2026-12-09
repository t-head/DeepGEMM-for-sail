import torch
import deep_gemm as dg
from deep_gemm.testing import calc_diff
from deep_gemm.utils.math import ceil_div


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


def check_add_norm(m, n, k, *, with_bias=False, check_accuracy=True):
    """Check the in-place residual and the normalized output of a BF16 projection."""
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.randn(m, k, **opts)
    b = torch.randn(n, k, **opts)
    gamma = torch.randn(n, **opts)
    residual = torch.randn(m, n, **opts)
    out = torch.empty_like(residual)
    bias = torch.randn(n, **opts) if with_bias else None

    # The kernel updates residual in place. Compute the reference before the call.
    if check_accuracy:
        torch.backends.cuda.matmul.allow_tf32 = False
        projection = a.float() @ b.float().T
        if with_bias:
            projection += bias.float()
        updated = (projection + residual.float()).bfloat16()
        x = updated.float()
        expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * gamma.float()

    if with_bias:
        dg.experimental.bf16_gemm_nt_with_bias_add_norm(a, b, bias, gamma, residual, out)
    else:
        dg.experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, out)
    if check_accuracy:
        assert calc_diff(residual, updated) < 1e-5
        assert calc_diff(out, expected.bfloat16()) < 1e-5


def check_rounded_residual(m, offset, *, with_bias):
    """Checks both the updated BF16 residual and RMSNorm of that rounded value.

    Args:
        m: Number of output rows.
        offset: Storage offset in elements used to exercise alignment.
        with_bias: Whether to supply a bias tensor.
    """
    n, k = 1024, 1024 if with_bias else 2816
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
    residual.fill_(.5 if with_bias else -256)
    versions = residual._version, out._version
    if with_bias:
        bias = torch.full((n,), -256, **opts)
        dg.experimental.bf16_gemm_nt_with_bias_add_norm(a, b, bias, gamma, residual, out)
        expected = b[:, 1].float() + .5
    else:
        dg.experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, out)
        expected = b[:, 1].float()
    assert (residual._version, out._version) == (versions[0] + 1, versions[1] + 1)
    assert torch.equal(residual, expected.bfloat16().expand_as(residual))
    reference = expected * torch.rsqrt(expected.square().mean() + 1e-6)
    torch.testing.assert_close(out, reference.bfloat16().expand_as(out), rtol=.008, atol=0)


def check_norm_graph_replay(with_bias):
    """Checks that captured AddNorm reads new values from the same buffers."""
    n, k, m = 1024, 1024 if with_bias else 2816, 65
    options = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(m, k, **options)
    b = torch.zeros(n, k, **options)
    bias = torch.zeros(n, **options) if with_bias else None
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
        if with_bias:
            bias.copy_(column * value)
            expected += bias.float()
        expected = (expected + residual.float()).bfloat16()
        x = expected.float()
        reference = (x * gamma.float() * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-6)).bfloat16()
        graph.replay()
        assert torch.equal(residual, expected)
        torch.testing.assert_close(out, reference, rtol=.008, atol=0)
        if with_bias:
            assert torch.equal(bias, (column * value).bfloat16())
        assert torch.equal(gamma, ((column + value) / 8).bfloat16())


def check_swiglu(m, n, k, *, check_accuracy=True):
    """Check the gate and up projections against an FP32 SwiGLU reference."""
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.randn(m, k, **opts)
    b = torch.randn(n, k, **opts)
    out = torch.empty(m, n // 2, **opts)
    dg.experimental.bf16_gemm_nt_with_swiglu(a, b, out)
    if check_accuracy:
        torch.backends.cuda.matmul.allow_tf32 = False
        gate, up = (a.float() @ b.float().T).chunk(2, dim=1)
        expected = torch.nn.functional.silu(gate) * up
        assert calc_diff(out, expected.bfloat16()) < 1e-5


def fp8_operand(rows, k, gran, *, scale_rows=1, check_accuracy=True):
    """Build E4M3 values, FP32 scales and an optional dequantized reference."""
    values = torch.randn(rows, k, device="cuda").to(torch.float8_e4m3fn)
    shape = (ceil_div(rows, scale_rows), ceil_div(k, gran))
    scales = torch.exp2(torch.randint(-3, 4, shape, device="cuda").float())
    reference = None
    if check_accuracy:
        expanded = scales.repeat_interleave(scale_rows, 0).repeat_interleave(gran, 1)
        reference = values.float() * expanded[:rows, :k]
    return (values, scales), reference


def check_fp8_bias(m, n, k, *, channelwise=False, fp32=False, check_accuracy=True):
    """Check FP8 NT GEMM with an independent output-typed row bias."""
    gran = k if channelwise else 128
    a, lhs = fp8_operand(m, k, gran, check_accuracy=check_accuracy)
    b, rhs = fp8_operand(n, k, gran, scale_rows=1 if channelwise else 128, check_accuracy=check_accuracy)
    out = torch.empty(m, n, device="cuda", dtype=torch.float32 if fp32 else torch.bfloat16)
    bias = torch.randn(1, n, device="cuda", dtype=out.dtype)
    recipe = None if channelwise else (1, 128, 128)
    dg.fp8_gemm_nt(a, b, out, c=bias, recipe=recipe)
    if check_accuracy:
        torch.backends.cuda.matmul.allow_tf32 = False
        expected = lhs @ rhs.T + bias.float()
        assert calc_diff(out, expected.to(out.dtype)) < 1e-5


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
    if variant in ("add_norm", "bias_add_norm"):
        return check_add_norm(m, n, k, with_bias=variant == "bias_add_norm", check_accuracy=check_accuracy)
    if variant == "swiglu":
        return check_swiglu(m, n, k, check_accuracy=check_accuracy)
    if variant == "dense_fp8_bias":
        return check_fp8_bias(m, n, k, channelwise=bool(int(fields["channelwise"])),
                              fp32=bool(int(fields.get("fp32_out", 0))), check_accuracy=check_accuracy)
    if variant in ("segmented_k256_blockwise", "segmented_k256_channelwise"):
        from segmented_inputs import check_segmented_case
        return check_segmented_case(m, n, k, variant.removeprefix("segmented_k256_"),
                                    check_accuracy=check_accuracy)
    raise ValueError(f"Unknown DenseFused variant {variant!r}")
