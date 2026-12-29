# Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
# SPDX-License-Identifier: MIT

import pytest
import torch

import deep_gemm as dg
from segmented_inputs import check_segmented_case, segmented_fp8_inputs, segmented_fp8_reference


@pytest.mark.parametrize('quantization', ['blockwise', 'channelwise'])
@pytest.mark.parametrize('m,n,k', [(1, 128, 256), (17, 144, 256), (65, 640, 256),
                                  (17, 144, 512), (5, 128, 768), (1, 25600, 6144)])
def test_fp8_gemm_nt_segmented_k(m, n, k, quantization):
    """Checks the segmented FP8 projection against contiguous GEMM and CPU references.

    Args:
        m: Number of output rows.
        n: Number of columns in the projection (rows of the weight matrix).
        k: Total projection width across all segments.
        quantization: Blockwise or channelwise FP32 scales.
    """
    check_segmented_case(m, n, k, quantization)


@pytest.mark.parametrize('m,n,k', [(171, 11520, 6144), (205, 11520, 6144), (1161, 11520, 6144),
                                  (205, 7680, 3072), (935, 7680, 3072), (544, 24592, 512),
                                  (182, 11520, 3072), (276, 7680, 3072),
                                  (23, 25600, 6144), (1537, 1808, 512),
                                  (1352, 25600, 6144), (2497, 7168, 7168),
                                  (193, 7184, 7168), (256, 5120, 3072),
                                  (257, 4096, 4352), (384, 4112, 4096),
                                  (385, 4112, 4096)])
def test_segmented_prefill(m, n, k):
    """Check a masked row, two work waves and the cooperative K reduction."""
    check_segmented_case(m, n, k, 'blockwise', mn_major=True)


def test_segmented_rejects_inconsistent_segments():
    """The segment count must match B and the gaps must be 128 bytes."""
    a, _, b = segmented_fp8_inputs(1, 128, 512, 'channelwise')
    out = torch.empty(1, 128, dtype=torch.bfloat16, device='cuda')
    for width in (0, 256, 384):
        with pytest.raises(RuntimeError, match='Expected K = 256'):
            dg.experimental.fp8_gemm_nt_segmented_k(a, (b[0][:, :width].contiguous(), b[1]), out)
    with pytest.raises(RuntimeError, match='strides'):
        dg.experimental.fp8_gemm_nt_segmented_k((a[0].contiguous(), a[1]), b, out)


@pytest.mark.parametrize('mode', ['blockwise', 'channelwise'])
def test_segmented_row_pitches(mode):
    """Check row-padded weights and outputs against the contiguous call."""
    a, _, b = segmented_fp8_inputs(17, 144, 512, mode)
    weight = torch.empty(144, 544, dtype=b[0].dtype, device='cuda')[:, :512]
    weight.copy_(b[0])
    out = torch.full((17, 160), -1, dtype=torch.bfloat16, device='cuda')
    ref = torch.empty(17, 144, dtype=torch.bfloat16, device='cuda')
    dg.experimental.fp8_gemm_nt_segmented_k(a, b, ref)
    dg.experimental.fp8_gemm_nt_segmented_k256(a, (weight, b[1]), out[:, :144])
    torch.testing.assert_close(out[:, :144], ref, rtol=0, atol=0)
    assert out[:, 144:].eq(-1).all()


def test_segmented_rejects_mixed_scale_types_and_shapes():
    """Check that both operands use the same scale scheme."""
    a, _, b = segmented_fp8_inputs(1, 128, 256, 'blockwise')
    out = torch.empty(1, 128, dtype=torch.bfloat16, device='cuda')
    packed = torch.zeros_like(a[1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match='two FP32 scales'):
        dg.experimental.fp8_gemm_nt_segmented_k((a[0], packed), b, out)
    with pytest.raises(RuntimeError, match='Invalid block-wise or channel-wise'):
        dg.experimental.fp8_gemm_nt_segmented_k((a[0], a[1][:, :1]), b, out)


@pytest.mark.parametrize('k', [256, 512])
def test_segmented_unaligned_storage_offset(k):
    """Checks that an unaligned input view gives the same result as contiguous A."""
    m, n = 17, 128
    a, dense_a, b = segmented_fp8_inputs(m, n, k, 'blockwise')
    storage = torch.empty(m * (k // 256) * 384 + 1, dtype=torch.uint8, device='cuda')
    shifted = storage[1:].view(m, k // 256, 384)[..., :256].view(a[0].dtype)
    shifted.view(torch.uint8).copy_(a[0].view(torch.uint8))
    actual = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')
    expected = torch.empty_like(actual)
    dg.fp8_gemm_nt(dense_a, b, expected)
    dg.experimental.fp8_gemm_nt_segmented_k((shifted, a[1]), b, actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('quantization', ['blockwise', 'channelwise'])
@pytest.mark.parametrize('k', [256, 512])
def test_segmented_last_row_without_trailing_padding(quantization, k):
    """Checks the final logical row when storage ends before the next padding gap.

    Args:
        quantization: Scale layout, either "blockwise" or "channelwise".
        k: Total logical reduction width.
    """
    m, n = 17, 128
    a, dense_a, b = segmented_fp8_inputs(m, n, k, quantization)
    segments = k // 256
    storage = torch.empty(m * segments * 384, dtype=torch.uint8, device='cuda')
    data = storage[128:]
    view = data.as_strided((m, segments, 256), (segments * 384, 384, 1))
    view.copy_(a[0].view(torch.uint8))
    actual = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')
    expected = torch.empty_like(actual)
    dg.fp8_gemm_nt(dense_a, b, expected)
    dg.experimental.fp8_gemm_nt_segmented_k((view.view(a[0].dtype), a[1]), b, actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('m,n', [(0, 128), (17, 0)])
@pytest.mark.parametrize('mode', ['blockwise', 'channelwise'])
def test_segmented_empty_projection(m, n, mode):
    a, _, b = segmented_fp8_inputs(m, n, 512, mode)
    out = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')
    dg.experimental.fp8_gemm_nt_segmented_k256(a, b, out)


@pytest.mark.parametrize("name", ["fp8_gemm_nt_segmented_k", "fp8_gemm_nt_segmented_k256"])
@pytest.mark.parametrize("packed", [True, False])
def test_segmented_rejects_groupwise_k32(name, packed):
    """Reject both packed UE8M0 and FP32 K32 groups on both API names."""
    m, n, k = 17, 144, 512
    a, _, b = segmented_fp8_inputs(m, n, k, 'blockwise')
    out = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')

    def scales(rows):
        if packed:
            aligned = (rows + 3) // 4 * 4
            return torch.full((k // 128, aligned), 0x7f7f7f7f, dtype=torch.int32, device='cuda').T[:rows]
        return torch.ones(rows, k // 32, device='cuda')

    with pytest.raises(RuntimeError, match='two FP32 scales' if packed else 'Invalid block-wise or channel-wise'):
        getattr(dg.experimental, name)((a[0], scales(m)), (b[0], scales(n)), out)


@pytest.mark.parametrize("m,n,k,mode", [
    (141, 512, 1024, "channelwise"),
    # Exercise the persistent panel and cooperative tail with MN-major scales.
    (171, 11520, 6144, "blockwise"),
    (205, 11520, 6144, "blockwise"),
    (205, 7680, 3072, "blockwise"),
    (385, 4112, 4096, "blockwise"),
])
def test_segmented_graph_replay(m, n, k, mode):
    """Change both FP8 operands and scales in place, keeping segment gaps poisoned."""
    a, _, b = segmented_fp8_inputs(m, n, k, mode)
    if mode == "blockwise":
        a = (a[0], a[1].T.contiguous().T)
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")

    def call():
        dg.experimental.fp8_gemm_nt_segmented_k(a, b, out)

    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for _ in range(2):
        updated, dense, weight = segmented_fp8_inputs(m, n, k, mode)
        for dst, src in zip(a + b, updated + weight):
            dst.copy_(src)
        graph.replay()
        expected = segmented_fp8_reference(dense, weight, mode)
        assert dg.testing.calc_diff(out.cpu(), expected) < 1e-3


@pytest.mark.parametrize("mode", ["blockwise", "channelwise"])
@pytest.mark.parametrize("neg_operand", ["a", "sa", "b", "sb", "d"])
def test_segmented_rejects_lazy_negative_views(mode, neg_operand):
    """Reject PyTorch lazy-negative views on every segmented FP8 operand."""
    m, n, k = 17, 128, 256
    (a, sa), _, (b, sb) = segmented_fp8_inputs(m, n, k, mode)
    d = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    tensors = {"a": a, "sa": sa, "b": b, "sb": sb, "d": d}
    tensors[neg_operand] = torch._neg_view(tensors[neg_operand])
    with pytest.raises(RuntimeError, match="lazy negative"):
        dg.experimental.fp8_gemm_nt_segmented_k(
            (tensors["a"], tensors["sa"]), (tensors["b"], tensors["sb"]), tensors["d"]
        )


@pytest.mark.parametrize("mode", ["blockwise", "channelwise"])
def test_segmented_b_sub128b_alignment_fallback(mode):
    """B with 16B-only (non-128B) alignment must fall back cleanly off the AIU path."""
    m, n, k = 17, 128, 512
    a, dense_a, b = segmented_fp8_inputs(m, n, k, mode)
    offset_bytes = 16
    storage = torch.empty(n * k + offset_bytes, dtype=torch.uint8, device="cuda")
    b_shifted = storage[offset_bytes:].view(n, k).view(b[0].dtype)
    b_shifted.view(torch.uint8).copy_(b[0].view(torch.uint8))
    assert b_shifted.data_ptr() % 16 == 0 and b_shifted.data_ptr() % 128 != 0
    actual = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    dg.experimental.fp8_gemm_nt_segmented_k(a, (b_shifted, b[1]), actual)
    expected = segmented_fp8_reference(dense_a, b, mode)
    assert dg.testing.calc_diff(actual.cpu(), expected) < 1e-3


@pytest.mark.parametrize("m,n,k,mn_major", [
    (1, 128, 2048, False),     # sparse_split_k path in default mode
    (205, 11520, 6144, True),  # SegmentedTail split-K path in default mode
])
def test_segmented_deterministic_disables_split_k(m, n, k, mn_major):
    """Deterministic mode must bypass split-K paths and remain bitwise reproducible."""
    a, dense_a, b = segmented_fp8_inputs(m, n, k, "blockwise")
    if mn_major:
        a = (a[0], a[1].T.contiguous().T)
    out0 = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    out1 = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    try:
        dg.use_deterministic_algorithms(True)
        dg.experimental.fp8_gemm_nt_segmented_k(a, b, out0)
        dg.experimental.fp8_gemm_nt_segmented_k(a, b, out1)
    finally:
        dg.use_deterministic_algorithms(False)
    assert torch.equal(out0, out1)
    expected = segmented_fp8_reference(dense_a, b, "blockwise")
    assert dg.testing.calc_diff(out0.cpu(), expected) < 1e-3


@pytest.mark.parametrize("m,n,k,mode,mn_major", [
    (141, 512, 1024, "channelwise", False),
    (171, 11520, 6144, "blockwise", True),   # Panel path
    (205, 11520, 6144, "blockwise", True),   # Tail cooperative path
])
def test_segmented_compile_only_mode(m, n, k, mode, mn_major):
    """Compile-only mode must skip driver occupancy queries, workspace alloc, and launch."""
    a, _, b = segmented_fp8_inputs(m, n, k, mode)
    if mn_major:
        a = (a[0], a[1].T.contiguous().T)
    out = torch.full((m, n), -7.0, dtype=torch.bfloat16, device="cuda")
    prev_mode = dg.get_compile_mode()
    try:
        dg.set_compile_mode(1)
        dg.experimental.fp8_gemm_nt_segmented_k(a, b, out)
    finally:
        dg.set_compile_mode(prev_mode)
    assert torch.all(out == -7.0)
