"""Build the experiment against this checkout and its pinned ACTLIZE headers."""

import os
from pathlib import Path

from torch.utils.cpp_extension import load


def load_probe():
    source = Path(__file__).resolve().parents[3]
    package = source / "deep_gemm"
    sdk = Path(
        os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME") or "/usr/local/PPU_SDK"
    )
    actlize = source / "third-party/actlize_v1.0.0"
    includes = [
        sdk / "targets/x86_64-linux/include",
        sdk / "include",
        sdk / "include/cccl",
        source / "csrc",
        source / "deep_gemm/include",
        actlize,
        actlize / "include",
        actlize / "tools",
        source / "third-party/fmt/include",
    ]
    libdirs = [sdk / part for part in ("lib", "lib64", "lib64/stubs")]
    module = load(
        name="dg_n_tail_probe",
        sources=[str(Path(__file__).with_name("probe.cpp"))],
        extra_include_paths=[str(path) for path in includes if path.is_dir()],
        extra_cflags=["-O2", "-std=c++17", "-DUSE_HGGC", "-DDG_HGGC_SUPPORT_PCH=1"],
        extra_ldflags=[f"-L{path}" for path in libdirs if path.is_dir()]
        + [
            "-lhggc",
            "-lhggcrt1",
            "-lhgrtc",
            "-lacblasLt",
            "-lc10_cuda",
            "-ltorch_cuda",
        ],
        with_cuda=False,
    )
    # Point the JIT at the exact headers used by this checkout, including
    # uninstalled worktrees. Keep the generated include tree in the build cache.
    root = Path(module.__file__).parent / "jit_package"
    inc = root / "include"
    vendor = inc / "actlize_v1.0.0"
    vendor.mkdir(parents=True, exist_ok=True)
    links = [
        (inc / "deep_gemm", package / "include/deep_gemm"),
        (vendor / "tools", actlize / "tools"),
    ]
    links.extend((vendor / part.name, part) for part in (actlize / "include").iterdir())
    for dest, target in links:
        try:
            dest.symlink_to(target)
        except FileExistsError:
            if dest.resolve() != target.resolve():
                raise RuntimeError(f"Build cache belongs to another checkout: {dest}")
    module.initialize(str(root), str(sdk))
    return module


if __name__ == "__main__":
    print(load_probe().__file__)
