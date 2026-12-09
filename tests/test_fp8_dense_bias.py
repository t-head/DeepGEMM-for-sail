# Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
# SPDX-License-Identifier: MIT

import pytest
import torch
import deep_gemm as dg
from deep_gemm.testing import calc_diff
from dense_gemm_case import check_fp8_bias, fp8_operand
from quantization import quant_activation


@pytest.mark.parametrize("m", [1, 17, 65])
def test_blockwise_row_bias(m):
    check_fp8_bias(m, 5120, 3072)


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


@pytest.mark.parametrize("m,n,k", [(2049, 1792, 672), (2113, 2048, 1024), (2337, 4224, 7168)])
def test_blockwise_bias_across_tiles(m, n, k):
    """Different scales on each K panel expose stale scale or operand slots."""
    torch.backends.cuda.matmul.allow_tf32 = False
    groups = (k + 127) // 128
    a = torch.randn(m, k, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
    sa = torch.rand(m, groups, device="cuda")
    sb = torch.rand(n // 128, groups, device="cuda")
    bias = torch.randn(1, n, device="cuda", dtype=torch.bfloat16)
    out = bias.new_empty(m, n)
    lhs = a.float() * sa.repeat_interleave(128, dim=1)[:, :k]
    rhs = b.float() * sb.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:, :k]
    product = lhs @ rhs.T
    for c in (None, bias, -bias, None):
        dg.fp8_gemm_nt((a, sa), (b, sb), out, c=c, recipe=(1, 128, 128))
        expected = product if c is None else product + c.float()
        assert calc_diff(out, expected.to(out)) < 1e-3


@pytest.mark.parametrize("m,n,k", [(1, 160, 256), (141, 576, 512), (257, 192, 288)])
def test_fp8_channelwise_row_bias(m, n, k):
    """Use the same row scales before, during and after a biased call."""
    torch.manual_seed(274)
    a, sa = quant_activation(torch.randn(m, k, device="cuda", dtype=torch.bfloat16))
    b, sb = quant_activation(torch.randn(n, k, device="cuda", dtype=torch.bfloat16))
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(1, n, device="cuda", dtype=out.dtype) * k ** 0.5
    product = (a.float().cpu() * sa.cpu()) @ (b.float().cpu() * sb.cpu()).T
    for c in (None, bias, -bias, None):
        dg.fp8_gemm_nt((a, sa), (b, sb), out, c=c)
        expected = product if c is None else product + c.float().cpu()
        assert calc_diff(out, expected.to(out)) < 1e-3


@pytest.mark.parametrize("channelwise", [False, True])
def test_default_recipe_fp32_bias(channelwise):
    """Check non-aligned output and partial alias rejection against FP64."""
    m, n, k = 3, 19, 256
    a = torch.randn(m, k, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
    sa = torch.rand(m, 1 if channelwise else 2, device="cuda") + 0.25
    sb = torch.rand(n if channelwise else 1, sa.size(1), device="cuda") + 0.25
    bias = torch.randn(1, n, device="cuda")
    d = bias.new_empty(m, n)
    with pytest.raises(RuntimeError, match="overlap"):
        dg.fp8_gemm_nt((a, sa), (b, sb), d, c=d[:1])
    dg.fp8_gemm_nt((a, sa), (b, sb), d, c=bias)
    gran = k if channelwise else 128
    lhs = a.float().cpu().double() * sa.cpu().double().repeat_interleave(gran, 1)
    rhs = b.float().cpu().double() * sb.cpu().double().repeat_interleave(gran, 1)
    expected = lhs @ rhs.T + bias.cpu().double()
    error = (d.cpu().double() - expected).abs()
    assert torch.all(error <= 1e-4 * (lhs.abs() @ rhs.abs().T) + 2e-6)
    assert error.norm() < 2e-4 * expected.norm()


@pytest.mark.parametrize("m", [0, 1, 17])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("gran", [32, 128])
def test_reject_unsupported_row_bias(m, packed, gran):
    """Reject unsupported per-row recipes, even for empty and single-row calls."""
    n, k = 128, 256

    def invalid_pair(rows):
        values = torch.ones(rows, k, device="cuda").to(torch.float8_e4m3fn)
        width = gran * (4 if packed else 1)
        scales = torch.ones(rows, (k + width - 1) // width, device="cuda",
                            dtype=torch.int32 if packed else torch.float32)
        return values, scales

    a, b = invalid_pair(m), invalid_pair(n)
    bias = torch.ones(1, n, device="cuda", dtype=torch.bfloat16)
    out = bias.new_empty(m, n)
    with pytest.raises(RuntimeError, match="row bias requires"):
        dg.fp8_gemm_nt(a, b, out, c=bias, recipe_a=(1, gran), recipe_b=(1, gran))
    with pytest.raises(RuntimeError, match="row bias requires"):
        dg.fp8_gemm_nt(a, b, out, c=bias, recipe=(1, 1, gran))
    if packed:
        with pytest.raises(RuntimeError, match="row bias requires"):
            dg.fp8_gemm_nt(a, b, out, c=bias)


@pytest.mark.parametrize("m", [1, 65])
def test_fp32_bias_fallback(m):
    """Cover single-row reduction and recomputation for non-power-of-two scales."""
    n, k = 128, 512
    a = torch.ones(m, k, device="cuda").to(torch.float8_e4m3fn)
    b = torch.ones(n, k, device="cuda").to(torch.float8_e4m3fn)
    sa = torch.ones(m, k // 128, device="cuda")
    sb = torch.ones(1, k // 128, device="cuda")
    sa[-1, -1] = 1 + 1 / 1024  # Exact in FP32 but rounds to one in BF16.
    bias = torch.arange(n, device="cuda", dtype=torch.float32).view(1, n)
    d = bias.new_empty(m, n)
    dg.fp8_gemm_nt((a, sa), (b, sb), d, c=bias, recipe_a=(1, 128), recipe_b=(128, 128))
    torch.testing.assert_close(d, sa.sum(1, keepdim=True) * 128 + bias, rtol=0, atol=0)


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
    sa = torch.ones(rows, 1, device="cuda")
    sb = torch.ones(n, 1, device="cuda")
    bias = torch.arange(n, device="cuda", dtype=torch.float32).view(1, n)
    out = torch.empty(rows, n, device="cuda")
    dg.fp8_gemm_nt((a, sa), (b, sb), out, c=bias)
    expected = a.cpu().float() @ b.cpu().float().T + bias.cpu()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("channelwise", [False, True])
def test_fp8_bias_graph_replay(channelwise):
    """Replays the same allocations with new FP8 operands, scales and row bias."""
    m, n, k = 141, 512, 512
    gran = k if channelwise else 128
    b_rows = 1 if channelwise else 128

    def operands():
        a, lhs = fp8_operand(m, k, gran)
        b, rhs = fp8_operand(n, k, gran, scale_rows=b_rows)
        bias = torch.randn(1, n, device="cuda", dtype=torch.bfloat16) * 32
        return (*a, *b, bias), (lhs.float().cpu() @ rhs.float().cpu().T + bias.float().cpu()).bfloat16()

    buffers, _ = operands()
    a, sa, b, sb, bias = buffers
    out = bias.new_empty(m, n)
    recipe = {} if channelwise else {"recipe": (1, 128, 128)}

    def call():
        dg.fp8_gemm_nt((a, sa), (b, sb), out, c=bias, **recipe)

    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for _ in range(2):
        updated, reference = operands()
        for dst, src in zip(buffers, updated):
            dst.copy_(src)
        graph.replay()
        assert calc_diff(out.cpu(), reference) < 1e-3


@pytest.mark.parametrize("channelwise", [False, True])
@pytest.mark.parametrize("neg_operand", ["a", "sa", "b", "sb", "bias", "d"])
def test_fp8_row_bias_rejects_lazy_negative_views(channelwise, neg_operand):
    """Reject PyTorch lazy-negative views on every FP8 row-bias operand."""
    m, n, k = 17, 128, 256
    gran = k if channelwise else 128
    b_rows = 1 if channelwise else 128
    (a, sa), _ = fp8_operand(m, k, gran)
    (b, sb), _ = fp8_operand(n, k, gran, scale_rows=b_rows)
    bias = torch.randn(1, n, device="cuda", dtype=torch.bfloat16)
    d = bias.new_empty(m, n)
    tensors = {"a": a, "sa": sa, "b": b, "sb": sb, "bias": bias, "d": d}
    tensors[neg_operand] = torch._neg_view(tensors[neg_operand])
    recipe = {} if channelwise else {"recipe": (1, 128, 128)}
    with pytest.raises(RuntimeError, match="lazy negative"):
        dg.fp8_gemm_nt((tensors["a"], tensors["sa"]), (tensors["b"], tensors["sb"]),
                       tensors["d"], c=tensors["bias"], **recipe)


@pytest.mark.parametrize("channelwise", [False, True])
def test_fp8_row_bias_compile_only_mode(channelwise):
    """Compile-only mode must build/cache without driver occupancy queries or launch."""
    m, n, k = 141, 512, 512
    gran = k if channelwise else 128
    b_rows = 1 if channelwise else 128
    (a, sa), _ = fp8_operand(m, k, gran)
    (b, sb), _ = fp8_operand(n, k, gran, scale_rows=b_rows)
    bias = torch.randn(1, n, device="cuda", dtype=torch.bfloat16)
    d = torch.full((m, n), -7.0, device="cuda", dtype=torch.bfloat16)
    recipe = {} if channelwise else {"recipe": (1, 128, 128)}
    prev_mode = dg.get_compile_mode()
    try:
        dg.set_compile_mode(1)
        dg.fp8_gemm_nt((a, sa), (b, sb), d, c=bias, **recipe)
    finally:
        dg.set_compile_mode(prev_mode)
    assert torch.all(d == -7.0)
