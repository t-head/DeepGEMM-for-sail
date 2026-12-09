import pytest
import torch

import deep_gemm as dg
from experimental.segmented_inputs import make_segmented_case, segmented_fp8_inputs


@pytest.mark.parametrize('quantization', ['blockwise', 'channelwise'])
@pytest.mark.parametrize('m,n,k', [(1, 128, 256), (17, 144, 512), (65, 640, 1024)])
def test_fp8_gemm_nt_segmented_k256(m, n, k, quantization):
    make_segmented_case(m, n, k, quantization)[2]()


def test_segmented_rejects_packed_mxfp8_and_mixed_scale_shapes():
    a, _, b = segmented_fp8_inputs(1, 128, 256, 'blockwise')
    out = torch.empty(1, 128, dtype=torch.bfloat16, device='cuda')
    packed = torch.zeros_like(a[1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match='FP32 block-wise or channel-wise scales'):
        dg.experimental.fp8_gemm_nt_segmented_k256((a[0], packed), b, out)
    with pytest.raises(RuntimeError, match='Invalid block-wise or channel-wise'):
        dg.experimental.fp8_gemm_nt_segmented_k256((a[0], a[1][:, :1]), b, out)
