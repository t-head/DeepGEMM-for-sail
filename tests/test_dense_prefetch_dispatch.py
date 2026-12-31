"""M890P channelwise FP8 tail coverage, including partial M and fallback."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check(m, n, dtype_name, expected, mode):
    import torch

    cache = Path(os.environ["DG_JIT_CACHE_DIR"])
    if mode == "lut":
        # A user table and an explicit config may select the same geometry.
        # Only the latter can opt into tail splitting.
        lut = cache / f"{torch.cuda.get_device_name()}_fp8_channelwise_densegemm.lut"
        lut.write_text(f"{m} {n} 5120 256 256 128 64 64 4\n")
        os.environ["SAIL_DEEPGEMM_LUT_PATH"] = str(cache)

    import deep_gemm
    from deep_gemm.testing import calc_diff

    torch.manual_seed(340)
    torch.backends.cuda.matmul.allow_tf32 = False
    k = 5120
    dtype = getattr(torch, dtype_name)

    def operand(rows):
        data = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        return (data * (7 if dtype == torch.int8 else 0.2)).to(dtype)

    a, b = operand(m), operand(n)
    sa, sb = [torch.rand(rows, device="cuda") + 0.5 for rows in (m, n)]
    if dtype == torch.int8:
        # Poison the padding so a unit-stride read cannot silently pass.
        sa = torch.stack((sa, torch.full_like(sa, float("nan"))), dim=1)[:, 0]
    out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    if mode == "limited":
        # Each case runs in a fresh process, so no global budget leaks to later tests.
        deep_gemm.set_num_sms(24)
        assert deep_gemm.get_num_sms() == 24
    configs = (39, 256, 256, 128, 64, 64, 4, (0, 0, 0))
    auto_select = mode in ("lut", "auto", "limited")
    deep_gemm.int8_gemm_nt((a, sa), (b, sb), out, configs=None if auto_select else configs)
    ref = ((a.float() * sa[:, None]) @ (b.float() * sb[:, None]).T).bfloat16()
    assert torch.isfinite(out).all().item()
    diff = calc_diff(out, ref)
    assert diff < 1e-4, diff
    sources = list(cache.glob("cache/kernel.*.*/kernel.cu"))
    assert len(sources) == 1, sources
    source = sources[0].read_text()
    names = set(re.findall(r"\bDense(?:GemmKernel|TailKernel[24])\b", source))
    assert names == {expected}, names
    if expected.startswith("DenseTail") or mode in ("prefetch", "limited"):
        assert re.search(r"\bTileScheduler,\s*true\b", source), "missing next-tile prefetch"
    assert ("Fp8ChannelwiseMainloop" in source) == (mode == "promotion")
    if mode == "lut":
        # Switching strategy in the same process must not alias the JIT key.
        out.fill_(float("nan"))
        deep_gemm.int8_gemm_nt((a, sa), (b, sb), out, configs=configs)
        assert torch.isfinite(out).all().item() and calc_diff(out, ref) < 1e-4
        extra = set(cache.glob("cache/kernel.*.*/kernel.cu")) - set(sources)
        assert len(extra) == 1 and "DenseTailKernel4" in extra.pop().read_text()
    print(dtype_name, m, n, k, expected, mode, diff)
    if mode in ("auto", "promotion"):
        # Each complete 128-element group cancels exactly. Splitting K across
        # warps can swallow the final unit before the large partials cancel.
        for rows, cols, depth in [(1, 640, 6144), (73, 2560, 6144)]:
            x = torch.full((rows, depth), 256.0, device="cuda")
            y = torch.zeros((depth // 128, 128), device="cuda")
            y[:-1, :32], y[:-1, 32:64] = 256, -256
            x[:, -128:] = 0
            x[:, -128] = 1
            x = x.to(dtype)
            sa, sb = [torch.ones((size, 1), device="cuda") for size in (rows, cols)]
            for residual in (1, 16):
                y[-1, 0] = residual
                rhs = y.view(1, depth).to(dtype).expand(cols, depth).contiguous()
                result = torch.full((rows, cols), float("nan"), device="cuda", dtype=torch.bfloat16)
                deep_gemm.fp8_gemm_nt((x, sa), (rhs, sb), result)
                assert (result == residual).all().item(), (mode, rows, cols, depth, residual)


if __name__ == "__main__":
    if len(sys.argv) == 6:
        check(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
    else:
        fp8 = "float8_e4m3fn"
        cases = [
            # One valid row in the last tile vs. 193 rows across all splits.
            (513, 6912, fp8, "DenseTailKernel4"),
            (513, 7936, fp8, "DenseTailKernel2"),
            (705, 6912, fp8, "DenseTailKernel4"),
            (705, 7936, fp8, "DenseTailKernel2"),
            # A single wave on 39 CUs can split, but has no next tile to prefetch.
            (256, 2048, fp8, "DenseTailKernel4"),
            (256, 4096, fp8, "DenseTailKernel2"),
            (512, 4608, fp8, "DenseGemmKernel"),
            (256, 9984, fp8, "DenseGemmKernel"),
            (513, 2112, fp8, "DenseGemmKernel"),
            (513, 6912, "int8", "DenseGemmKernel"),
        ]
        for m, n, dtype, expected, mode in [
            *((*case, "normal") for case in cases),
            (513, 5120, fp8, "DenseGemmKernel", "prefetch"),
            # Auto 256x256: 288 tiles leave 15 on 39 CUs, but no tail on 24.
            (3072, 6144, fp8, "DenseTailKernel2", "auto"),
            (3072, 6144, fp8, "DenseGemmKernel", "limited"),
            (528, 6912, fp8, "DenseGemmKernel", "lut"),
            (528, 6912, fp8, "DenseGemmKernel", "promotion"),
        ]:
            with tempfile.TemporaryDirectory() as cache:
                subprocess.run(
                    [sys.executable, __file__, str(m), str(n), dtype, expected, mode],
                    env=dict(os.environ, show_log="1", DG_JIT_CACHE_DIR=cache, SAIL_DEEPGEMM_LUT_PATH="",
                             DG_FP8_CHANNELWISE_PROMOTION="1" if mode == "promotion" else "0"),
                    check=True,
                )
