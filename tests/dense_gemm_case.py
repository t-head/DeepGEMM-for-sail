
import torch
import deep_gemm as dg


def make_case(kind, m, n, k, a4=False, b4=False, fp32=False, with_c=True,
              exact_segmented=True):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    size_n = n // 2 if kind == "swiglu" else n
    out = torch.empty(m, size_n, device="cuda", dtype=torch.float32 if fp32 else torch.bfloat16)
    bias = torch.randn(1, n, device="cuda", dtype=out.dtype)
    arrays = [out]
    reset = lambda: None
    a = torch.randn(m, k, **opts)
    b = torch.randn(n, k, **opts)
    arrays.extend((a, b))
    z = a.float() @ b.float().T
    if kind == "dense_bf16_bias":
        arrays.append(bias)
        run = lambda: dg.bf16_gemm_nt(a, b, out, c=bias)
        ref = z + bias.float()
    elif kind == "swiglu":
        run = lambda: dg.experimental.bf16_gemm_nt_with_swiglu_n5632_k1024(a, b, out)
        g, u = z.chunk(2, dim=1)
        ref = torch.nn.functional.silu(g)*u
    else:
        assert kind in ("add_norm", "bias_add_norm")
        residual = torch.randn_like(out)
        initial = residual.clone()
        gamma = torch.randn(n, **opts)
        arrays.extend((gamma, residual, residual))
        if kind == "add_norm":
            run = lambda: dg.experimental.bf16_gemm_nt_with_add_norm_n1024_k2816(a, b, gamma, residual, out)
        else:
            arrays.append(bias)
            run = lambda: dg.experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024(a, b, bias[0], gamma, residual, out)
            z += bias.float()
        r = (z + initial.float()).bfloat16()
        reset = lambda: residual.copy_(initial)
        ref = r.float()*torch.rsqrt(r.float().square().mean(-1, keepdim=True)+1e-6)*gamma.float()

    def check():
        def compare(actual, target):
            target = target.to(actual.dtype).float()
            actual = actual.float()
            error = (actual-target).square().sum()/(actual.square()+target.square()).sum().clamp_min(1e-20)
            assert error.item() < 1e-5, (kind, m, n, k, error.item())
        reset()
        run()
        compare(out, ref)
        if kind in ("add_norm", "bias_add_norm"):
            compare(residual, r)
    return run, reset, check, sum(t.numel()*t.element_size() for t in arrays)


def replay_case(fields):
    torch.backends.cuda.matmul.allow_tf32 = False

    _, _, check, _ = make_case(fields["variant"], int(fields["m"]), int(fields["n"]), int(fields["k"]),
                            bool(int(fields.get("a4", 0))), bool(int(fields.get("b4", 0))),
                            bool(int(fields.get("fp32_out", 0))), bool(int(fields.get("with_c", 1))))
    check()
