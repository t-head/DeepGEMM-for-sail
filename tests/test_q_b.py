"""Q_B weight/scale mapping, BF16 rounding, native RoPE and graph reuse."""
import unittest
import torch
import deep_gemm as dg
from utils import is_ppu1v5_device


def make_weights():
    torch.manual_seed(733427905)
    w = (torch.randn(32768, 1280, device='cuda') * 32).to(torch.float8_e4m3fn)
    s = (.001 * (1 + torch.arange(32768, device='cuda').float()[:, None] % 17 / 11)).contiguous()
    wp, sp = dg.prepare_q_b_packet_weights(w, s)
    return w, s, wp, sp


def rope_reference(raw, positions, cache):
    """CPU float64 emulation of fmaf with the other product rounded to FP32."""
    m = raw.shape[0]
    logical = raw.cpu().view(m, 32, 64, 16).transpose(1, 2).reshape(m, 64, 512).float()
    tail = logical[..., 448:].view(m, 64, 32, 2)
    a, b = tail[..., 0].clone(), tail[..., 1].clone()
    angles = cache.cpu()[positions.cpu().long()]
    cs, sn = angles[:, None, :32], angles[:, None, 32:]
    real = (a.double() * cs.double() + (-b * sn).double()).float().bfloat16()
    imag = (a.double() * sn.double() + (b * cs).double()).float().bfloat16()
    tail[..., 0], tail[..., 1] = real.float(), imag.float()
    return logical.clamp(-448, 448).to(torch.float8_e4m3fn).view(m, 64, 32, 16).transpose(1, 2).contiguous().view(m, 32768)


@torch.inference_mode()
def check_outputs(weights, m, configs=None):
    w, s, wp, sp = weights
    a = (torch.randn(m, 1280, device='cuda') * 32).to(torch.float8_e4m3fn)
    scale = (.02 * (1 + torch.arange(m, device='cuda').float()[:, None] % 13 / 17)).contiguous()
    if m:
        a.view(torch.uint8)[0].zero_()
    reference = torch.empty(m, 32768, device='cuda', dtype=torch.bfloat16)
    raw = torch.empty_like(reference)
    # Keep a guard row immediately after the last valid FP8 packet.
    storage = torch.empty(m + 1, 32768, device='cuda', dtype=torch.float8_e4m3fn)
    native = storage[:m]
    guard = storage[-1].view(torch.uint8)
    guard.fill_(0xA5)
    positions = (torch.arange(m, device='cuda') % 4).int()
    angle = torch.arange(128, device='cuda').float().view(4, 32) * .013
    cache = torch.cat((angle.cos(), angle.sin()), -1).contiguous()

    def original():
        dg.fp8_gemm_nt((a, scale), (w, s), reference, configs=configs)

    def candidate():
        dg.fp8_gemm_nt_q_b((a, scale), (wp, sp), raw, configs=configs)
        dg.fp8_gemm_nt_q_b((a, scale), (wp, sp), native, positions, cache, configs=configs)

    original(); candidate(); torch.cuda.synchronize()
    assert torch.equal(raw.view(torch.int16), reference.view(torch.int16))
    if not m:
        return
    if m in (49, 65, 128, 129, 255, 256, 257, 385, 512, 513, 640, 641, 1024, 1025, 2049):
        # An offset view is contiguous but cannot use float4 RoPE loads.
        shifted = cache.new_empty(cache.numel() + 1)[1:].view_as(cache).copy_(cache)
        other = torch.empty_like(native)
        dg.fp8_gemm_nt_q_b((a, scale), (wp, sp), other, positions, shifted, configs=configs)
        assert torch.equal(native.view(torch.uint8), other.view(torch.uint8))
    # Covers both ends of large M without a multi-GB CPU reference allocation.
    rows = torch.tensor(sorted(set(range(min(m, 8))) | set(range(max(0, m - 8), m))), device='cuda')
    def check_native():
        assert (guard == 0xA5).all()
        expected = rope_reference(reference.index_select(0, rows), positions.index_select(0, rows), cache)
        actual = native.view(torch.uint8).index_select(0, rows).cpu()
        assert torch.equal(actual, expected.view(torch.uint8))
    check_native()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        candidate()
    a.copy_((-a.float()).to(a.dtype))
    positions.add_(1).remainder_(cache.size(0))
    original(); graph.replay(); torch.cuda.synchronize()
    assert torch.equal(raw.view(torch.int16), reference.view(torch.int16))
    check_native()


@unittest.skipUnless(torch.cuda.is_available() and is_ppu1v5_device(), "requires PPU0015")
class TestQB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = make_weights()

    def test_outputs_and_graph_reuse(self):
        # Cover both M groupings with full, short and masked prefill tails.
        for m in [0, 1, 17, 48, 49, 64, 65, 96, 97, 128, 129, 255, 257, 384, 385, 512,
                  513, 640, 641, 1024, 1025, 1537, 2047, 2048, 2049, 2176, 2177, 2304, 2305, 2433, 8192]:
            with self.subTest(m=m):
                check_outputs(self.weights, m)

    def test_explicit_geometry_across_prefetch_boundary(self):
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        config = (sms, 256, 256, 128, 64, 64, 4, (262144, 128, 0))
        # Switch between full and masked rows with the same S4 geometry.
        for m in [512, 256, 257, 768, 1024, 1025, 2048, 512]:
            with self.subTest(m=m):
                check_outputs(self.weights, m, config)

    def test_worker_budget_replay(self):
        # At M=256, 36 workers leave 20 N tiles (no split), whereas 39
        # leave 11 (split and prefetch). Revisit the first budget after JIT.
        default = dg.get_num_sms()
        physical = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        if physical < 36:
            self.skipTest("requires at least 36 available workers")
        try:
            # 37 and 38 both prefetch, but have different column counts.
            for workers in (36, 39, 37, 38, 36):
                if workers > physical:
                    continue
                dg.set_num_sms(workers)
                shapes = (192, 256, 512, 513, 1024, 2049) if workers in (36, 39) else (256,)
                for m in shapes:
                    with self.subTest(workers=workers, m=m):
                        check_outputs(self.weights, m)
        finally:
            dg.set_num_sms(default)

    def test_b64_packet_replay(self):
        check_outputs(self.weights, 256)

    @torch.inference_mode()
    def test_validation(self):
        _, _, w, s = self.weights
        a = torch.zeros(1, 1280, device='cuda', dtype=torch.float8_e4m3fn)
        scale = torch.ones(1, 1, device='cuda')
        out = torch.empty(1, 32768, device='cuda', dtype=torch.float8_e4m3fn)
        with self.assertRaisesRegex(RuntimeError, 'requires positions'):
            dg.fp8_gemm_nt_q_b((a, scale), (w, s), out)
        with self.assertRaisesRegex(RuntimeError, 'output must be BF16 or FP8'):
            dg.fp8_gemm_nt_q_b((a, scale), (w, s), torch.empty_like(out, dtype=torch.float32))
        shifted = torch.empty(32769, device='cuda', dtype=torch.float8_e4m3fn)[1:].view(1, 32768)
        with self.assertRaisesRegex(RuntimeError, '16-byte aligned'):
            dg.fp8_gemm_nt_q_b((a, scale), (w, s), shifted)
        with self.assertRaisesRegex(RuntimeError, 'Invalid Q_B GEMM configuration'):
            dg.fp8_gemm_nt_q_b((a, scale), (w, s), torch.empty_like(out, dtype=torch.bfloat16),
                              configs=(39, 128, 256, 128, 64, 64, 0, (0, 0, 0)))


if __name__ == '__main__':
    unittest.main()
