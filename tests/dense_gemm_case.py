import torch
import deep_gemm as dg


def check_row_bias(m, n, k, fp32=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(m, n, device="cuda", dtype=torch.float32 if fp32 else torch.bfloat16)
    bias = torch.randn(1, n, device="cuda", dtype=out.dtype)
    expected = (a.float() @ b.float().T + bias.float()).to(out.dtype).float()
    dg.bf16_gemm_nt(a, b, out, c=bias)
    actual = out.float()
    error = (actual - expected).square().sum() / (actual.square() + expected.square()).sum().clamp_min(1e-20)
    assert error.item() < 1e-5, (m, n, k, error.item())


def check_case(kind, m, n, k, a4=False, b4=False, fp32=False, with_c=True):
    if kind == "dense_bf16_bias":
        return check_row_bias(m, n, k, fp32)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    size_n = n // 2 if kind == "swiglu" else n
    out = torch.empty(m, size_n, device="cuda", dtype=torch.float32 if fp32 else torch.bfloat16)
    bias = torch.randn(1, n, device="cuda", dtype=out.dtype)
    a = torch.randn(m, k, **opts)
    b = torch.randn(n, k, **opts)
    z = a.float() @ b.float().T
    if kind == "swiglu":
        run = lambda: dg.experimental.bf16_gemm_nt_with_swiglu_n5632_k1024(a, b, out)
        g, u = z.chunk(2, dim=1)
        ref = torch.nn.functional.silu(g)*u
    else:
        assert kind in ("add_norm", "bias_add_norm")
        residual = torch.randn_like(out)
        gamma = torch.randn(n, **opts)
        if kind == "add_norm":
            run = lambda: dg.experimental.bf16_gemm_nt_with_add_norm_n1024_k2816(a, b, gamma, residual, out)
        else:
            run = lambda: dg.experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024(a, b, bias[0], gamma, residual, out)
            z += bias.float()
        r = (z + residual.float()).bfloat16()
        ref = r.float()*torch.rsqrt(r.float().square().mean(-1, keepdim=True)+1e-6)*gamma.float()

    run()

    def compare(actual, target):
        target = target.to(actual.dtype).float()
        actual = actual.float()
        error = (actual-target).square().sum()/(actual.square()+target.square()).sum().clamp_min(1e-20)
        assert error.item() < 1e-5, (kind, m, n, k, error.item())

    compare(out, ref)
    if kind in ("add_norm", "bias_add_norm"):
        compare(residual, r)


def run_checkin(fields):
    torch.backends.cuda.matmul.allow_tf32 = False
    check_case(fields["variant"], int(fields["m"]), int(fields["n"]), int(fields["k"]),
               bool(int(fields.get("a4", 0))), bool(int(fields.get("b4", 0))),
               bool(int(fields.get("fp32_out", 0))), bool(int(fields.get("with_c", 1))))
