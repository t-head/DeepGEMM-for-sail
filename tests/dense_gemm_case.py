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


def run_checkin(fields, *, check_accuracy=True):
    """Runs the dense GEMM case described by a parsed case-list entry.

    Args:
        fields: Case-list mapping containing the variant, dimensions, and operator
            flags.
        check_accuracy: Whether to compare the device output with the reference.
    """
    assert fields["variant"] == "dense_bf16_bias"
    check_row_bias(int(fields["m"]), int(fields["n"]), int(fields["k"]), bool(int(fields.get("fp32_out", 0))),
                   check_accuracy=check_accuracy)
