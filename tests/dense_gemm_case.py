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


def packed_operand(rows, k, fp4, gran=32, *, scale_rows=1, packed=True):
    """Builds raw quantized data and packed scales together with a reference
    operand.

    Args:
        rows: Number of logical operand rows.
        k: Logical reduction length in elements.
        fp4: Whether to encode two E2M1 values per byte instead of one E4M3.
        gran: Number of K elements sharing each scale.
        scale_rows: Number of rows sharing each scale.
        packed: Whether to store scales as packed UE8M0 rather than FP32.

    Returns:
        A pair containing (quantized data, packed scales) and the corresponding
        scaled FP32 matrix.
    """
    # Vary exponents across both rows and K groups to expose lane/scale swaps.
    device = "cuda"
    groups = (k + gran - 1) // gran
    scales_rows = (rows + scale_rows - 1) // scale_rows
    exps = torch.randint(124, 131, (scales_rows, groups), device=device, dtype=torch.int32)
    scales = torch.exp2((exps - 127).float())
    if packed:
        cols = (groups + 3) // 4
        padded = torch.nn.functional.pad(exps, (0, 4 * cols - groups), value=127)
        word = torch.zeros((scales_rows, cols), device=device, dtype=torch.int32)
        for i in range(4):
            word |= padded[:, i::4] << (i * 8)
        sf = torch.empty_strided(word.shape, (1, max(4, (scales_rows + 3) // 4 * 4)),
                                 dtype=word.dtype, device=device)
        sf.copy_(word)
    else:
        sf = scales
    if fp4:
        bits = torch.randint(0, 16, (rows, k), device=device, dtype=torch.int32)
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=device)
        decoded = lut[(bits & 7).long()] * torch.where(bits < 8, 1., -1.)
        q = (bits[:, ::2] | (bits[:, 1::2] << 4)).to(torch.int8)
    else:
        q = torch.randn(rows, k, device=device).to(torch.float8_e4m3fn)
        decoded = q.float()
    return (q, sf), decoded * scales.repeat_interleave(scale_rows, 0).repeat_interleave(gran, 1)[:rows, :k]


def check_case(kind, m, n, k, a4=False, b4=False, fp32=False, with_c=True, *, check_accuracy=True,
               a_scales=(1, 32, True), b_scales=(1, 32, True)):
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
    if kind in ("segmented_k256_blockwise", "segmented_k256_channelwise"):
        from experimental.segmented_inputs import check_segmented_case
        return check_segmented_case(m, n, k, kind.removeprefix("segmented_k256_"), check_accuracy=check_accuracy)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    size_n = n // 2 if kind == "swiglu" else n
    out = torch.empty(m, size_n, device="cuda", dtype=torch.float32 if fp32 else torch.bfloat16)
    bias = torch.randn(1, n, device="cuda", dtype=out.dtype)
    if kind == "raw_scaled_gemm":
        ar, ak, ap = a_scales
        br, bk, bp = b_scales
        a, x = packed_operand(m, k, a4, ak, scale_rows=ar, packed=ap)
        b, w = packed_operand(n, k, b4, bk, scale_rows=br, packed=bp)
        # Only the implicit FP8 recipe selects one FP32 scale per row.
        channelwise = with_c and not a4 and not b4 and a_scales == b_scales == (1, k, False)
        recipes = {} if channelwise else dict(recipe_a=(ar, ak), recipe_b=(br, bk))
        run = lambda: dg.fp8_fp4_gemm_nt(a, b, out, c=bias if with_c else None, **recipes)
        ref = x @ w.T
        if kind == "raw_scaled_gemm" and with_c:
            ref += bias.float()
    else:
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
    def scales(operand):
        return (int(fields.get(f"{operand}_scale_rows", 1)), int(fields.get(f"{operand}_scale_k", 32)),
                bool(int(fields.get(f"{operand}_scale_packed", 1))))

    check_case(fields["variant"], int(fields["m"]), int(fields["n"]), int(fields["k"]),
               bool(int(fields.get("a4", 0))), bool(int(fields.get("b4", 0))),
               bool(int(fields.get("fp32_out", 0))), bool(int(fields.get("with_c", 1))),
               check_accuracy=check_accuracy, a_scales=scales("a"), b_scales=scales("b"))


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
