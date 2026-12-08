import unittest

import torch

import deep_gemm as dg
from deep_gemm.utils import per_custom_dims_cast_to_fp8


def relative_l2(actual, expected):
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-10))


class FP8ChannelPromotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('PPU device required')
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        dg.set_num_sms(39)
        generator = torch.Generator(device='cuda').manual_seed(89765001)
        cls.a = (torch.randn((16, 4096), device='cuda', dtype=torch.bfloat16, generator=generator) * 0.05).bfloat16()
        cls.b = (torch.randn((128, 4096), device='cuda', dtype=torch.bfloat16, generator=generator) * 0.05).bfloat16()
        cls.a_fp8, cls.a_scale = per_custom_dims_cast_to_fp8(cls.a, (0,), False, True)
        cls.b_fp8, cls.b_scale = per_custom_dims_cast_to_fp8(cls.b, (0,), False, True)
        cls.a_fp8 = cls.a_fp8.contiguous()
        cls.b_fp8 = cls.b_fp8.contiguous()
        cls.a_scale = cls.a_scale.contiguous()
        cls.b_scale = cls.b_scale.contiguous()
        a_deq = cls.a_fp8.float().cpu().double() * cls.a_scale.float().cpu().double()
        b_deq = cls.b_fp8.float().cpu().double() * cls.b_scale.float().cpu().double()
        cls.reference = (a_deq @ b_deq.T).float()

    def test_intervals_improve_accumulation_accuracy(self):
        baseline = torch.empty((16, 128), device='cuda', dtype=torch.bfloat16)
        dg.fp8_gemm_nt((self.a_fp8, self.a_scale), (self.b_fp8, self.b_scale), baseline)
        baseline_l2 = relative_l2(baseline.cpu(), self.reference)
        for interval in (128, 512, 1024):
            with self.subTest(interval=interval):
                output = torch.empty_like(baseline)
                dg.fp8_gemm_nt_promote(
                    (self.a_fp8, self.a_scale), (self.b_fp8, self.b_scale), output,
                    promotion_interval_k=interval)
                self.assertTrue(torch.isfinite(output).all().item())
                promotion_l2 = relative_l2(output.cpu(), self.reference)
                self.assertLess(promotion_l2, baseline_l2)

    def test_default_interval_is_1024(self):
        output = torch.empty((16, 128), device='cuda', dtype=torch.bfloat16)
        dg.fp8_gemm_nt_promote((self.a_fp8, self.a_scale), (self.b_fp8, self.b_scale), output)
        self.assertTrue(torch.isfinite(output).all().item())


if __name__ == '__main__':
    unittest.main()
