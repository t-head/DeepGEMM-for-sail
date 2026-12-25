"""M890P channelwise FP8 tail coverage, including partial M and fallback."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check(m, n, dtype_name, expected):
    import torch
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
    out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    configs = (39, 256, 256, 128, 64, 64, 4, (0, 0, 0))
    deep_gemm.int8_gemm_nt((a, sa), (b, sb), out, configs=configs)
    ref = ((a.float() * sa[:, None]) @ (b.float() * sb[:, None]).T).bfloat16()
    assert torch.isfinite(out).all().item()
    diff = calc_diff(out, ref)
    assert diff < 1e-4, diff
    sources = list(Path(os.environ["DG_JIT_CACHE_DIR"]).glob("cache/kernel.*.*/kernel.cu"))
    assert len(sources) == 1, sources
    names = set(re.findall(r"\bDense(?:GemmKernel|TailKernel[124])\b", sources[0].read_text()))
    assert names == {expected}, names
    print(dtype_name, m, n, k, expected, diff)


if __name__ == "__main__":
    if len(sys.argv) == 5:
        check(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
    else:
        fp8 = "float8_e4m3fn"
        for m, n, dtype, expected in [
            # One valid row in the last tile vs. 193 rows across all splits.
            (513, 6912, fp8, "DenseTailKernel4"),
            (513, 7936, fp8, "DenseTailKernel2"),
            (705, 6912, fp8, "DenseTailKernel4"),
            (705, 7936, fp8, "DenseTailKernel2"),
            (513, 5120, fp8, "DenseTailKernel1"),
            # A single wave on 39 CUs can split, but has no next tile to prefetch.
            (256, 2048, fp8, "DenseTailKernel4"),
            (256, 4096, fp8, "DenseTailKernel2"),
            (512, 4608, fp8, "DenseGemmKernel"),
            (256, 9984, fp8, "DenseGemmKernel"),
            (513, 2112, fp8, "DenseGemmKernel"),
            (513, 6912, "int8", "DenseGemmKernel"),
        ]:
            with tempfile.TemporaryDirectory() as cache:
                subprocess.run(
                    [sys.executable, __file__, str(m), str(n), dtype, expected],
                    env=dict(os.environ, DG_JIT_CACHE_DIR=cache),
                    check=True,
                )
