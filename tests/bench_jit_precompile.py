"""Compare synchronous warmup and asynchronous DeepJIT precompilation on a PPU.

Run from the checkout after building, with the package on PYTHONPATH.
Every timed worker gets an empty disk cache. Replay runs in a separate,
untimed process and must reuse the binaries without recompilation.
"""
import argparse
import json
import os
import re
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


SHAPES = ((16, 256, 512), (64, 256, 512), (128, 1024, 2048), (384, 2048, 1024))
WIDE_SHAPES = SHAPES + ((37, 2056, 1056), (127, 136, 128), (512, 512, 4096),
                        (512, 48, 4096), (1024, 4096, 64))
DEFAULT_MODES = ("sync", "async1", "async4")
MODES = (*DEFAULT_MODES, "async8", "async16")


def worker(mode, workload):
    import torch
    import deep_gemm as dg

    torch.manual_seed(1115)
    tensors = []
    shapes = WIDE_SHAPES if workload == "wide" else SHAPES
    for m, n, k in shapes:
        a, b = (torch.randn((r, k), device="cuda", dtype=torch.bfloat16) for r in (m, n))
        variants = ((a.dtype, False),)
        if workload != "small":
            variants = [(dtype, bias) for dtype in (a.dtype, torch.float32) for bias in (False, True)]
        for dtype, bias in variants:
            out = torch.full((m, n), 21, device="cuda", dtype=dtype)
            c = torch.randn_like(out) if bias else None
            tensors.append((a, b, out, c))
    torch.cuda.synchronize()
    dg.get_jit()
    dg.set_compile_mode(int(mode == "sync"))
    start = time.perf_counter()
    # Repeat each specialization to exercise duplicate submission.
    for a, b, out, c in tensors * 2:
        if c is None:
            dg.bf16_gemm_nt(a, b, out)
        else:
            dg.bf16_gemm_nt(a, b, out, c=c)
    submitted = time.perf_counter()
    for a, b, out, c in tensors:
        if mode == "replay":
            ref = a.float() @ b.float().T
            if c is not None:
                ref += c.float()
            error = (out.float() - ref).norm() / ref.norm()
            if not error < 0.005:
                raise RuntimeError(f"incorrect replay, relative L2 {error.item()}")
        elif not torch.all(out == 21):
            raise RuntimeError("warmup unexpectedly launched a kernel")
    print("SUBMIT_MS", (submitted - start) * 1000, flush=True)
    # Normal process teardown joins all workers and propagates compile errors.


def run_worker(mode, cache, workload):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("DG_JIT_", "DJ_JIT_")) and k != "HGGC_WARM_UP"}
    env.update(DG_JIT_CACHE_DIR=str(cache), OMP_NUM_THREADS="1")
    if mode.startswith("async"):
        env.update(DG_JIT_DRY_RUN="1", DG_JIT_COMPILE_THREADS=mode[5:])
    start = time.perf_counter()
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", mode, "--workload", workload]
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    if result.returncode != 0:
        raise RuntimeError(f"{mode} failed ({result.returncode})\n{result.stdout}\n{result.stderr}")
    submit, = [float(x.split()[1]) for x in result.stdout.splitlines() if x.startswith("SUBMIT_MS ")]
    peak = max(map(int, re.findall(r"\| running (\d+)", result.stderr)), default=0)
    return elapsed, submit, peak


def artifacts(cache):
    files = {}
    for marker in (cache / "cache").glob("*/.committed"):
        binary = marker.parent / "kernel.hgbin"
        stat = binary.stat()
        if not stat.st_size:
            raise RuntimeError(f"empty binary {binary}")
        files[marker.parent.name] = (stat.st_ino, stat.st_mtime_ns)
    if not files:
        raise RuntimeError("no kernels published")
    return files


def benchmark(repeats, modes, workload):
    totals = {m: [] for m in modes}
    expected = None
    for r in range(repeats):
        for mode in (modes if r % 2 == 0 else reversed(modes)):
            with tempfile.TemporaryDirectory(prefix="dg-precompile-") as directory:
                cache = Path(directory)
                elapsed, submit, peak = run_worker(mode, cache, workload)
                before = artifacts(cache)
                if expected is None:
                    expected = sorted(before)
                if sorted(before) != expected:
                    raise RuntimeError(f"{mode} generated a different set of kernels")
                run_worker("replay", cache, workload)
                if artifacts(cache) != before:
                    raise RuntimeError(f"{mode} replay changed the disk cache")
                totals[mode].append(elapsed)
                print(json.dumps(dict(mode=mode, trial=r + 1, workload=workload,
                                      peak_workers=peak, submit_ms=round(submit, 3),
                                      process_s=round(elapsed, 3), kernels=len(before),
                                      replay="passed")), flush=True)
    print("CACHE_KEYS", json.dumps(expected))
    print("MEDIAN_PROCESS_S", json.dumps({m: round(statistics.median(ts), 3) for m, ts in totals.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--modes", nargs="+", default=DEFAULT_MODES, choices=MODES)
    parser.add_argument("--workload", default="small", choices=("small", "extended", "wide"),
                        help="Four BF16 NT shapes, four with output/C variants, or nine with the same variants")
    parser.add_argument("--worker", choices=(*MODES, "replay"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.workload)
    elif args.repeats < 1:
        parser.error("--repeats must be positive")
    else:
        benchmark(args.repeats, args.modes, args.workload)
