# Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
# SPDX-License-Identifier: MIT

import torch
import deep_gemm as dg
from deep_gemm.testing import calc_diff


def segmented_fp8_inputs(m, n, k, quantization):
    """Builds matching segmented and contiguous FP8 inputs with the same scales.

    Args:
        m: Number of output rows.
        n: Number of columns in the projection (rows of the weight matrix).
        k: Logical reduction length in FP8 elements, a multiple of 256.
        quantization: Scale layout, either "blockwise" or "channelwise".

    Returns:
        Three (values, scales) pairs for segmented A, contiguous A, and contiguous
        B. The two versions of A share their scale tensor.
    """
    device = 'cuda'
    dtype = torch.float8_e4m3fn
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16).to(dtype)
    w = torch.randn(n, k, device=device, dtype=torch.bfloat16).to(dtype)
    # Fill the padding with E4M3FN NaNs so an incorrect read is visible.
    storage = torch.full((m, k // 256, 384), 0x7f, dtype=torch.uint8, device=device)
    segmented = storage[..., :256].view(dtype)
    segmented.view(torch.uint8).copy_(x.view(torch.uint8).view(m, k // 256, 256))
    if quantization == 'channelwise':
        scale_a_shape, scale_b_shape = (m, 1), (n, 1)
    else:
        assert quantization == 'blockwise'
        scale_a_shape, scale_b_shape = (m, k // 128), ((n + 127) // 128, k // 128)
    scale_a = torch.rand(scale_a_shape, device=device) + 0.25
    scale_b = torch.rand(scale_b_shape, device=device) + 0.25
    return (segmented, scale_a), (x, scale_a), (w, scale_b)


def segmented_fp8_reference(a, b, quantization):
    """Computes a CPU reference from dense FP8 values and their scales.

    Args:
        a: Contiguous activation values [M, K] and their scales.
        b: Contiguous weight values [N, K] and their scales.
        quantization: Scale layout, either "blockwise" or "channelwise".

    Returns:
        A BF16 CPU tensor holding the scaled NT product.
    """
    def unpack(pair):
        values, scales = pair
        return values.float().cpu(), scales.float().cpu()

    x, scale_a = unpack(a)
    w, scale_b = unpack(b)
    if quantization == 'blockwise':
        scale_a = scale_a.repeat_interleave(128, dim=1)
        scale_b = scale_b.repeat_interleave(128, dim=0)[:w.shape[0]].repeat_interleave(128, dim=1)
    return ((x * scale_a) @ (w * scale_b).T).to(torch.bfloat16)


def check_segmented_case(m, n, k, quantization, *, check_accuracy=True, mn_major=False):
    """Runs segmented FP8 GEMM and optionally compares dense and CPU references.

    Args:
        m: Number of output rows.
        n: Number of columns in the projection (rows of the weight matrix).
        k: Logical reduction length; a positive multiple of 256.
        quantization: Scale layout, either "blockwise" or "channelwise".
        mn_major: Store activation scales with unit row stride.
        check_accuracy: Whether to compare the device output with the reference.
    """
    a, dense_a, b = segmented_fp8_inputs(m, n, k, quantization)
    if mn_major:
        scales = a[1].T.contiguous().T
        a, dense_a = (a[0], scales), (dense_a[0], scales)
    out = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')

    dg.experimental.fp8_gemm_nt_segmented_k(a, b, out)
    if not check_accuracy:
        return
    expected = segmented_fp8_reference(dense_a, b, quantization)
    dense_out = torch.empty_like(out)
    dg.fp8_gemm_nt(dense_a, b, dense_out)
    assert calc_diff(out.cpu(), expected) < 1e-3
    assert calc_diff(out.cpu(), dense_out.cpu()) < 1e-5
