"""M890P channelwise FP8 tail coverage, including partial M and fallback."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check(n, dtype_name, expected):
    import torch
    import deep_gemm
    from deep_gemm.testing import calc_diff

    torch.manual_seed(340)
    torch.backends.cuda.matmul.allow_tf32 = False
    m, k = 513, 5120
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
    if len(sys.argv) == 4:
        check(int(sys.argv[1]), *sys.argv[2:])
    else:
        # 39 CUs; three M tiles give remainders 3, 15 and 21 respectively.
        for n, dtype, expected in [
            (6912, "float8_e4m3fn", "DenseTailKernel4"),
            (7936, "float8_e4m3fn", "DenseTailKernel2"),
            (5120, "float8_e4m3fn", "DenseTailKernel1"),
            (2112, "float8_e4m3fn", "DenseGemmKernel"),
            (6912, "int8", "DenseGemmKernel"),
        ]:
            with tempfile.TemporaryDirectory() as cache:
                subprocess.run(
                    [sys.executable, __file__, str(n), dtype, expected],
                    env=dict(os.environ, DG_JIT_CACHE_DIR=cache),
                    check=True,
                )
