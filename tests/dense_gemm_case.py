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


def replay_case(fields):
    assert fields["variant"] == "dense_bf16_bias"
    check_row_bias(int(fields["m"]), int(fields["n"]), int(fields["k"]), bool(int(fields.get("fp32_out", 0))))
