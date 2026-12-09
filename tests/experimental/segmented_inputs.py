import torch
import deep_gemm as dg
from deep_gemm.testing import calc_diff, count_bytes


def segmented_fp8_inputs(m, n, k, quantization):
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
    x, scale_a = (t.float().cpu() for t in a)
    w, scale_b = (t.float().cpu() for t in b)
    if quantization == 'blockwise':
        scale_a = scale_a.repeat_interleave(128, dim=1)
        scale_b = scale_b.repeat_interleave(128, dim=0)[:w.shape[0]].repeat_interleave(128, dim=1)
    return ((x * scale_a) @ (w * scale_b).T).to(torch.bfloat16)


def make_segmented_case(m, n, k, quantization):
    a, dense_a, b = segmented_fp8_inputs(m, n, k, quantization)
    out = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')

    def run():
        dg.experimental.fp8_gemm_nt_segmented_k256(a, b, out)

    def check():
        expected = segmented_fp8_reference(dense_a, b, quantization)
        dense_out = torch.empty_like(out)
        dg.fp8_gemm_nt(dense_a, b, dense_out)
        run()
        assert calc_diff(out.cpu(), expected) < 1e-3
        assert calc_diff(out.cpu(), dense_out.cpu()) < 1e-5

    return run, lambda: None, check, count_bytes(a, b, out)
