import pytest
import torch

import deep_gemm as dg
from experimental.segmented_inputs import check_segmented_case, segmented_fp8_inputs


@pytest.mark.parametrize('quantization', ['blockwise', 'channelwise'])
@pytest.mark.parametrize('m,n', [(1, 128), (17, 144), (65, 640)])
def test_fp8_gemm_nt_segmented_k(m, n, quantization):
    """Checks the fixed-K FP8 projection against contiguous GEMM and CPU references.

    Args:
        m: Number of output rows.
        n: Number of columns in the projection (rows of the weight matrix).
        quantization: Scale layout, either "blockwise" or "channelwise".
    """
    check_segmented_case(m, n, 256, quantization)


def test_segmented_rejects_multiple_segments():
    """Checks that oversized B and multi-segment A are rejected independently."""
    a, _, b = segmented_fp8_inputs(1, 128, 512, 'channelwise')
    out = torch.empty(1, 128, dtype=torch.bfloat16, device='cuda')
    with pytest.raises(RuntimeError, match='Expected K = 256, got 512'):
        dg.experimental.fp8_gemm_nt_segmented_k(a, b, out)
    with pytest.raises(RuntimeError, match=r'Expected A \[M, 1, 256\]'):
        dg.experimental.fp8_gemm_nt_segmented_k(a, (b[0][:, :256].contiguous(), b[1]), out)


def test_segmented_rejects_packed_mxfp8_and_mixed_scale_shapes():
    """Checks rejection of integer-packed scales and mismatched FP32 scale layouts."""
    a, _, b = segmented_fp8_inputs(1, 128, 256, 'blockwise')
    out = torch.empty(1, 128, dtype=torch.bfloat16, device='cuda')
    packed = torch.zeros_like(a[1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match='FP32 block-wise or channel-wise scales'):
        dg.experimental.fp8_gemm_nt_segmented_k((a[0], packed), b, out)
    with pytest.raises(RuntimeError, match='Invalid block-wise or channel-wise'):
        dg.experimental.fp8_gemm_nt_segmented_k((a[0], a[1][:, :1]), b, out)


def test_segmented_unaligned_storage_offset():
    """Checks that an unaligned input view gives the same result as contiguous A."""
    m, n, k = 17, 128, 256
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
def test_segmented_last_row_without_trailing_padding(quantization):
    """Checks the final logical row when storage ends before the next padding gap.

    Args:
        quantization: Scale layout, either "blockwise" or "channelwise".
    """
    m, n, k = 17, 128, 256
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
