import pytest
import torch

import deep_gemm as dg
from experimental.segmented_inputs import check_segmented_case, segmented_fp8_inputs


@pytest.mark.parametrize('quantization', ['blockwise', 'channelwise'])
@pytest.mark.parametrize('m,n,k', [(1, 128, 256), (17, 144, 512), (65, 640, 1024)])
def test_fp8_gemm_nt_segmented_k256(m, n, k, quantization):
    check_segmented_case(m, n, k, quantization)


def test_segmented_rejects_packed_mxfp8_and_mixed_scale_shapes():
    a, _, b = segmented_fp8_inputs(1, 128, 256, 'blockwise')
    out = torch.empty(1, 128, dtype=torch.bfloat16, device='cuda')
    packed = torch.zeros_like(a[1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match='FP32 block-wise or channel-wise scales'):
        dg.experimental.fp8_gemm_nt_segmented_k256((a[0], packed), b, out)
    with pytest.raises(RuntimeError, match='Invalid block-wise or channel-wise'):
        dg.experimental.fp8_gemm_nt_segmented_k256((a[0], a[1][:, :1]), b, out)


def test_segmented_unaligned_storage_offset():
    m, n, k = 17, 128, 512
    a, dense_a, b = segmented_fp8_inputs(m, n, k, 'blockwise')
    storage = torch.empty(m * (k // 256) * 384 + 1, dtype=torch.uint8, device='cuda')
    shifted = storage[1:].view(m, k // 256, 384)[..., :256].view(a[0].dtype)
    shifted.view(torch.uint8).copy_(a[0].view(torch.uint8))
    actual = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')
    expected = torch.empty_like(actual)
    dg.fp8_gemm_nt(dense_a, b, expected)
    dg.experimental.fp8_gemm_nt_segmented_k256((shifted, a[1]), b, actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('quantization', ['blockwise', 'channelwise'])
def test_segmented_last_row_without_trailing_padding(quantization):
    m, n, k = 17, 128, 512
    a, dense_a, b = segmented_fp8_inputs(m, n, k, quantization)
    segments = k // 256
    storage = torch.empty(m * segments * 384, dtype=torch.uint8, device='cuda')
    data = storage[128:]
    view = data.as_strided((m, segments, 256), (segments * 384, 384, 1))
    view.copy_(a[0].view(torch.uint8))
    actual = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')
    expected = torch.empty_like(actual)
    dg.fp8_gemm_nt(dense_a, b, expected)
    dg.experimental.fp8_gemm_nt_segmented_k256((view.view(a[0].dtype), a[1]), b, actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
