import pytest
import torch
import deep_gemm as dg
from deep_gemm.testing import calc_diff
from dense_gemm_case import check_case, packed_operand


SHAPES = [
    ('raw_scaled_gemm', 5120, 3072, False, False),
    ('raw_scaled_gemm', 5120, 3072, False, True),
    ('raw_scaled_gemm', 5120, 3072, True, True),
]


@pytest.mark.parametrize("m", [1, 17])
@pytest.mark.parametrize("kind,n,k,a4,b4", SHAPES)
def test_contract(kind, n, k, a4, b4, m):
    """Checks the raw scaled GEMM for the selected pair of operand formats.

    Args:
        kind: Operator variant selected by the case list.
        n: Number of columns in the projection (rows of the weight matrix).
        k: Logical reduction length in elements.
        a4: Whether A uses packed E2M1 instead of E4M3.
        b4: Whether B uses packed E2M1 instead of E4M3.
        m: Number of output rows.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    check_case(kind, m, n, k, a4, b4)


@pytest.mark.parametrize("kind,n,k,a4,b4", SHAPES)
def test_partial_tile_after_full_tiles(kind, n, k, a4, b4):
    """Checks the trailing row after a full 64-row tile against the reference.

    Args:
        kind: Operator variant selected by the case list.
        n: Number of columns in the projection (rows of the weight matrix).
        k: Logical reduction length in elements.
        a4: Whether A uses packed E2M1 instead of E4M3.
        b4: Whether B uses packed E2M1 instead of E4M3.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    check_case(kind, 65, n, k, a4, b4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_prepared_fp8_product_with_row_bias(dtype):
    """Checks the FP8 product and broadcast bias on the operand-preparation path.

    Args:
        dtype: Scalar type of the bias and output.
    """
    m, n, k = 65, 128, 128
    a = torch.ones(m, k, device="cuda").to(torch.float8_e4m3fn)
    b = torch.ones(n, k, device="cuda").to(torch.float8_e4m3fn)
    sa = torch.ones(m, 1, device="cuda")
    sb = torch.ones(n, 1, device="cuda")
    bias = torch.arange(n, device="cuda", dtype=dtype).view(1, n)
    d = torch.empty(m, n, device="cuda", dtype=dtype)
    dg.fp8_gemm_nt((a, sa), (b, sb), d, c=bias)
    torch.testing.assert_close(d, torch.full_like(d, k) + bias, rtol=0, atol=0)


def test_raw_default_recipe_and_inplace_fp32():
    """Checks default scales, channel-wise bias, and in-place FP32 output."""
    # The default FP32 scale recipe is per A row and per 128 B rows/columns.
    m, n, k = 3, 19, 256
    a = torch.randn(m, k, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
    sa = torch.rand(m, 2, device="cuda") + 0.25
    sb = torch.rand(1, 2, device="cuda") + 0.25
    # Keep the reference independent of device BLAS and its TF32/FP32 math mode.
    x = a.float().cpu().double()
    w = b.float().cpu().double()
    d = torch.empty(m, n, device="cuda")
    def check_dot(lhs, rhs, bias=None):
        """Checks the shared output against the FP64 reference dot product.

        Args:
            lhs: Scaled FP64 CPU activations [M, K].
            rhs: Scaled FP64 CPU weights [N, K].
            bias: Optional device addend, broadcast over the reference product.
        """
        expected = lhs @ rhs.T
        if bias is not None:
            expected += bias.cpu().double()
        error = (d.cpu().double() - expected).abs()
        # Normalize by dot-product magnitudes to cover cancellation near zero.
        assert torch.all(error <= 1e-4 * (lhs.abs() @ rhs.abs().T) + 2e-6)
        assert error.norm() < 2e-4 * expected.norm()

    dg.fp8_fp4_gemm_nt((a, sa), (b, sb), d)
    check_dot(x * sa.cpu().double().repeat_interleave(128, 1), w * sb.cpu().double().repeat_interleave(128, 1))
    before = d.clone()
    dg.fp8_fp4_gemm_nt((a, sa), (b, sb), d, c=d)
    assert torch.equal(d, before + before)
    with pytest.raises(RuntimeError):
        dg.fp8_fp4_gemm_nt((a, sa), (b, sb), d, c=d[:1])

    bias = torch.randn(1, n, device="cuda")
    dg.fp8_gemm_nt((a, sa), (b, sb), d, c=bias)
    assert torch.equal(d, before + bias)
    sb = torch.rand(n, 1, device="cuda")
    dg.fp8_gemm_nt((a, sa[:, :1]), (b, sb), d, c=bias)
    check_dot(x * sa[:, :1].cpu().double(), w * sb.cpu().double(), bias)


@pytest.mark.parametrize("a4,b4", [(False, False), (False, True)])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m,k", [(1, 512), (31, 2048), (40, 5120), (61, 5120),
                                (65, 256), (65, 2048), (96, 5120), (513, 256)])
def test_packed_scaled_cancellation_and_extreme_rows(a4, b4, out_dtype, m, k):
    """Checks cancellation before rounding and isolates rows with exceptional scale
    codes.

    Args:
        a4: Whether A uses packed E2M1 instead of E4M3.
        b4: Whether B uses packed E2M1 instead of E4M3.
        out_dtype: Scalar type used for the bias and output.
        m: Number of output rows.
        k: Logical reduction length in elements.
    """
    # Two nonzero K groups contribute 256 and 0.25. Converting the
    # projection to BF16 before adding bias would lose the entire answer.
    # M31/N1152/K2048 enters the long-K AIU path. M40/N7168/K5120 checks
    # the three-row-tile reuse crossover; M61/N5120/K5120 checks preparation.
    # M65/96 exercises the native FP4 row-tail and three-tile B-panel reuse;
    # other cases cover decode and the existing large-M preparation path.
    n = (7168 if m in (40, 96) else 5120 if m == 61 else
         2560 if m == 65 and k == 2048 else 1152 if m == 31 else 128)
    def operand(rows, fp4):
        """Builds sparse quantized rows with nonzero values in the first two K32
        groups.

        Args:
            rows: Number of logical operand rows.
            fp4: Whether to encode two E2M1 values per byte instead of one E4M3.

        Returns:
            A device tensor of packed E2M1 bytes or E4M3 values.
        """
        if fp4:
            data = torch.zeros(rows, k // 2, dtype=torch.int8, device="cuda")
            data[:, 0], data[:, 16] = 2, 1
        else:
            data = torch.zeros(rows, k, device="cuda")
            data[:, 0], data[:, 32] = 1, .5
            data = data.to(torch.float8_e4m3fn)
        return data
    def pack(exponents):
        """Packs four UE8M0 codes per word in the aligned scale layout.

        Args:
            exponents: Integer UE8M0 codes indexed by row and K32 group.

        Returns:
            An int32 device matrix with MN-major scale storage.
        """
        rows = exponents.size(0)
        out = torch.empty_strided((rows, k // 128), (1, ((rows + 3) // 4) * 4), device="cuda", dtype=torch.int32)
        words = exponents[:, ::4].clone()
        for offset in (1, 2, 3):
            words |= exponents[:, offset::4] << (8 * offset)
        return out.copy_(words)
    a, b = operand(m, a4), operand(n, b4)
    ea = torch.full((m, k // 32), 127, device="cuda", dtype=torch.int32)
    eb = torch.full((n, k // 32), 127, device="cuda", dtype=torch.int32)
    ea[:, 0] = 135
    bias = torch.full((1, n), -256, device="cuda", dtype=out_dtype)
    out = torch.empty((m, n), device="cuda", dtype=out_dtype)
    def run():
        """Recomputes the output with the current exponent tables and row bias."""
        dg.fp8_fp4_gemm_nt((a, pack(ea)), (b, pack(eb)), out, c=bias, recipe=(1, 1, 32))
    run()
    assert torch.all(out == .25)
    # The last row and one column require the full scale range. The other
    # rows/columns keep the exact cancellation result, including the tail.
    ea[-1, 0], eb[-1, 0] = 247, 7
    ea[-1, 2] = 255
    run()
    assert torch.isnan(out[-1]).all()
    assert torch.all(out[:-1, :-1] == .25)
    assert torch.all(out[:-1, -1] == torch.tensor(-255.75, device="cuda", dtype=out_dtype))


@pytest.mark.parametrize("a4,b4", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("m,k", [(1, 3072), (64, 256), (64, 3072)])
def test_format_and_k_dependent_scale_limits(a4, b4, m, k):
    """Checks the format-specific lower and K-dependent upper scale boundaries.

    Args:
        a4: Whether A uses packed E2M1 instead of E4M3.
        b4: Whether B uses packed E2M1 instead of E4M3.
        m: Number of output rows.
        k: Logical reduction length in elements.
    """
    n = 64
    def operand(rows, fp4, small):
        """Builds an operand at one of the scale-range boundaries.

        Args:
            rows: Number of logical operand rows.
            fp4: Whether to encode two E2M1 values per byte instead of one E4M3.
            small: Whether to use the lower scale limit and a single nonzero
                element; otherwise fills the row at the upper limit.

        Returns:
            The (quantized values, scales) pair and the scaled nonzero scalar used
            by the reference.
        """
        value = (.5 if fp4 else 2. ** -9) if small else (6. if fp4 else 448.)
        exponent = (-62 if fp4 else -54) if small else (127 - (k - 1).bit_length()) // 2 - (3 if fp4 else 9)
        word = (0x01010101 * (exponent + 127) + 2 ** 31) % 2 ** 32 - 2 ** 31
        sf = torch.empty_strided((rows, k // 128), (1, max(4, rows)), dtype=torch.int32, device="cuda").fill_(word)
        if fp4:
            data = torch.zeros(rows, k // 2, dtype=torch.int8, device="cuda")
            if small:
                data[:, 0] = 1    # First low nibble is +0.5.
            else:
                data.fill_(0x77)  # Both nibbles are +6.
        else:
            data = torch.zeros(rows, k, device="cuda")
            data[:, :1 if small else k] = value
            data = data.to(torch.float8_e4m3fn)
        return (data, sf), value * 2. ** exponent

    for small in (True, False):
        a, av = operand(m, a4, small)
        b, bv = operand(n, b4, small)
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        dg.fp8_fp4_gemm_nt(a, b, out, recipe=(1, 1, 32))
        ref = torch.full_like(out, av * bv * (1 if small else k))
        torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.parametrize("rows,offset", [(64, 0), (65, 0), (64, 1)])
def test_mn_fp8_word_and_byte_layouts(rows, offset):
    """Checks the word-aligned and byte-copy paths for transposed E4M3 input.

    Args:
        rows: Number of logical operand rows.
        offset: Storage offset in elements used to exercise alignment.
    """
    torch.manual_seed(517)
    k, n = 96, 128
    storage = torch.empty(k * rows + offset, device="cuda", dtype=torch.float8_e4m3fn)
    data = storage[offset:].view(k, rows)
    data.copy_(torch.randint(-4, 5, (k, rows), device="cuda"))
    a = data.T
    b = torch.randint(-4, 5, (n, k), device="cuda").to(torch.float8_e4m3fn)
    sa = torch.ones(rows, k // 32, device="cuda")
    sb = torch.ones(n, k // 32, device="cuda")
    bias = torch.arange(n, device="cuda", dtype=torch.float32).view(1, n)
    out = torch.empty(rows, n, device="cuda")
    dg.fp8_fp4_gemm_nt((a, sa), (b, sb), out, c=bias, recipe=(1, 1, 32))
    expected = a.cpu().float() @ b.cpu().float().T + bias.cpu()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("m,n,k", [(1, 128, 16384), (17, 5120, 3072),
                                   (65, 2560, 2048), (96, 7168, 5120)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_packed_fp4_row_bias(m, n, k, dtype):
    """Checks random packed FP4 operands and a row bias against an FP32 reference.

    Args:
        m: Number of output rows.
        n: Number of columns in the projection (rows of the weight matrix).
        k: Logical reduction length in elements.
        dtype: Scalar type of the output and bias.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(274)
    a, x = packed_operand(m, k, True)
    b, w = packed_operand(n, k, True)
    product = x @ w.T
    # Give the bias and product comparable magnitudes so a missing bias is observable.
    bias = (torch.randn(1, n, device="cuda") * product.square().mean().sqrt()).to(dtype)
    expected = (product + bias.float()).to(dtype)
    out = torch.empty(m, n, device="cuda", dtype=dtype)
    dg.fp8_fp4_gemm_nt(a, b, out, c=bias, recipe=(1, 1, 32))
    assert calc_diff(out, expected) < 1e-5

    # A NaN scale in the last row must affect only that row.
    a[1][-1, 0] = -1  # Four packed UE8M0 NaN codes.
    dg.fp8_fp4_gemm_nt(a, b, out, c=bias, recipe=(1, 1, 32))
    assert torch.isnan(out[-1]).all()
    if m > 1:
        assert calc_diff(out[:-1], expected[:-1]) < 1e-5


@pytest.mark.parametrize("k", [32, 96, 576])
def test_raw_float_scale_repair_with_k_major_fp4(k):
    """Checks exceptional FP32 scales with a packed K-major FP4 right operand.

    Args:
        k: Logical reduction length in elements.
    """
    m, n = 65, 130
    torch.manual_seed(173)
    # Integer E4M3 times half-integer E2M1 makes each unscaled K32 dot exact.
    # This isolates nibble addressing and repair from tensor MMA rounding.
    x = torch.randint(-4, 5, (m, k), device="cuda").to(torch.float8_e4m3fn)
    codes = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.uint8)
    w = (codes[:, ::2] | (codes[:, 1::2] << 4)).view(torch.int8)
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    values = lut[(codes & 7).long()] * torch.where(codes < 8, 1., -1.)
    sa = torch.ones(m, (k + 127) // 128, device="cuda")
    sb = torch.ones(n, k // 32, device="cuda")
    sa[-1, 0] = .7
    sb[1, -1] = -.3
    bias = torch.randn(1, n, device="cuda")
    for width in (128, 130):
        out = torch.empty(m, width, device="cuda")
        dg.fp8_fp4_gemm_nt((x, sa), (w[:width], sb[:width]), out, c=bias[:, :width].contiguous(),
                           recipe_a=(1, 128), recipe_b=(1, 32))
        a_ref = x.cpu().double() * sa.cpu().double().repeat_interleave(128, 1)[:, :k]
        b_ref = values[:width].cpu().double() * sb[:width].cpu().double().repeat_interleave(32, 1)
        ref = a_ref @ b_ref.T + bias[:, :width].cpu().double()
        torch.testing.assert_close(out.cpu().double(), ref, rtol=2e-4, atol=5e-4)


@pytest.mark.parametrize("side", ["lhs", "rhs"])
@pytest.mark.parametrize("transpose_entry", [False, True])
def test_row_bias_rejects_mn_major_fp4(side, transpose_entry):
    """Checks rejection of MN-major packed FP4 after applying the entry-point
    transpose.

    Args:
        side: Which operand is the MN-major FP4 view, either "lhs" or "rhs".
        transpose_entry: Whether to reach NT through its NN or TT wrapper.
    """
    rows, k = 64, 128
    mn_major = torch.empty(k, rows // 2, device="cuda", dtype=torch.int8).T
    fp8 = torch.empty(rows, k, device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.ones(rows, k // 32, device="cuda")
    bias = torch.ones(1, rows, device="cuda")
    out = torch.empty(rows, rows, device="cuda")
    packed = (mn_major.T, scales.T) if transpose_entry else (mn_major, scales)
    if side == "lhs":
        op = dg.fp8_fp4_gemm_tt if transpose_entry else dg.fp8_fp4_gemm_nt
        a, b = packed, (fp8, scales)
    else:
        op = dg.fp8_fp4_gemm_nn if transpose_entry else dg.fp8_fp4_gemm_nt
        a, b = (fp8, scales), packed
    with pytest.raises(RuntimeError, match="Packed FP4 operands must be K-major"):
        op(a, b, out, c=bias, recipe=(1, 1, 32))
