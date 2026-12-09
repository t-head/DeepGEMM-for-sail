"""Segmented acceptance follows the existing Sail FP8 GEMM value criterion.

The primary reference is BF16 matmul of the inputs BEFORE FP8 quantization,
as in tests/utils.py::construct. Decoded-FP8 and cancellation references are
additional diagnostics, not a requirement to reproduce one accumulation order.
"""
from deep_gemm.testing.numeric import calc_diff

FP8_DIFF_LIMIT = 0.001


def assert_fp8_close(actual, reference):
    diff = calc_diff(actual, reference)
    assert diff < FP8_DIFF_LIMIT, f"Sail FP8 calc_diff={diff}, limit={FP8_DIFF_LIMIT}"
    return diff
