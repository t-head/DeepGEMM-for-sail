import torch

import deep_gemm
from test_mega_mhc import make_case
from test_v41f_qkv_lora import require_m890, run_case
from test_v41f_wv_o_proj import check_projection


def test_dsv41_dense_pow2():
    require_m890()
    previous = deep_gemm.get_dsv41_dense_pow2()
    try:
        # Revisit the same shapes to exercise the in-process JIT cache.
        for enabled in (False, True, False):
            deep_gemm.set_dsv41_dense_pow2(enabled)
            assert deep_gemm.get_dsv41_dense_pow2() == enabled
            run_case(32, 32768, check_replay=True)
            check_projection(256, graph=True)
            inputs, out, _ = make_case(tokens=32, hidden=5120, sf_layout='token_fp4')
            inputs['x'][0].zero_()
            inputs['residual'][0].zero_()
            deep_gemm.mega_mhc(**inputs, **out)
            y = out['y_bf16'].float()
            peak = y.abs().amax(dim=-1, keepdim=True)
            scale = peak.clamp_min(1e-10) * (1.0 / 448)
            if enabled:
                scale = (peak.clamp_min(1e-4) / 448).log2().ceil().exp2()
                expected = (y / scale).to(torch.float8_e4m3fn)
                assert torch.equal(out['y_fp8'].view(torch.uint8), expected.view(torch.uint8))
            torch.testing.assert_close(out['y_token_sf'], scale, rtol=0, atol=0)
        deep_gemm.set_dsv41_dense_pow2(True)
        run_case(129, 36864, check_replay=True, check_producer=True)
        check_projection(512, graph=True)
    finally:
        deep_gemm.set_dsv41_dense_pow2(previous)
