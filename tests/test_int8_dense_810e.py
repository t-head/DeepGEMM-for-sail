"""Compare ZW810E dense W8A8 dispatch with the legacy path."""

import argparse
import os

import torch

import deep_gemm


LEGACY_SHAPES = (
    (2112, 7168), (24576, 1536), (36864, 7168), (4096, 7168),
    (7168, 16384), (7168, 18432), (7168, 2048),
)
MATRIX_SHAPES = (
    (33280, 5376), (5632, 16896), (5120, 5888), (15872, 5632), (14848, 4864),
    (4096, 4096), (12288, 4096), (4096, 12288), (5376, 13568),
    (1024, 16896), (640, 16640), (320, 2176), (72, 3456), (80, 384), (80, 128),
)


def capture(operation):
    operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(16):
            operation()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def time_graph(graph):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(5):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / 80


def check_case(m, n, k):
    def inputs(rows):
        return torch.randint(-128, 128, (rows, k), dtype=torch.int8, device="cuda")

    a, b = inputs(m), inputs(n)
    sa = torch.rand(m, 1, device="cuda") / 128
    sb = torch.rand(n, 1, device="cuda") / 128
    legacy = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    adaptive = torch.empty_like(legacy)

    def gemm(out):
        deep_gemm.int8_gemm_nt((a, sa), (b, sb), out)

    os.environ["DG_INT8_810E_ADAPTIVE"] = "0"
    old_graph = capture(lambda: gemm(legacy))
    os.environ["DG_INT8_810E_ADAPTIVE"] = "1"
    new_graph = capture(lambda: gemm(adaptive))
    assert torch.equal(legacy, adaptive), f"legacy mismatch for {(m, n, k)}"

    rows, cols = min(m, 7), min(n, 13)
    dot = a[:rows].cpu().int() @ b[:cols].cpu().int().T
    ref = (dot.float() * sa[:rows].cpu() * sb[:cols].cpu().T).bfloat16()
    assert torch.equal(adaptive[:rows, :cols].cpu(), ref), f"INT32 reference mismatch for {(m, n, k)}"

    samples = [(time_graph(old_graph), time_graph(new_graph)),
               tuple(reversed((time_graph(new_graph), time_graph(old_graph))))]
    old_us, new_us = (sum(x) / len(samples) for x in zip(*samples))
    print(f"M={m:5d} N={n:5d} K={k:5d} legacy={old_us:10.3f} us "
          f"adaptive={new_us:10.3f} us speedup={old_us / new_us:.3f}x", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--matrix", action="store_true")
    selection.add_argument("--legacy-lut", action="store_true")
    selection.add_argument("--shape", type=int, nargs=3, action="append", metavar=("M", "N", "K"))
    parser.add_argument("--num-sms", type=int)
    args = parser.parse_args()
    if "ZW810E" not in torch.cuda.get_device_name():
        parser.error("requires ZW810E")
    if args.num_sms is not None:
        deep_gemm.set_num_sms(args.num_sms)
    torch.manual_seed(42)
    if args.shape:
        for shape in args.shape:
            check_case(*shape)
    elif args.legacy_lut:
        for n, k in LEGACY_SHAPES:
            for m in range(16, 129, 16):
                check_case(m, n, k)
    elif args.matrix:
        for n, k in dict.fromkeys(LEGACY_SHAPES + MATRIX_SHAPES):
            for m in (1, 8, 32, 33, 47, 48, 49, 64, 65, 72, 80, 96, 112, 127, 128, 1024):
                check_case(m, n, k)
        for n, k in MATRIX_SHAPES[:5]:
            check_case(10240, n, k)
    else:
        for m, n, k in ((33, 320, 128), (47, 320, 256), (48, 320, 384), (49, 320, 512),
                        (48, 5184, 384), (65, 72, 768), (72, 5120, 5888),
                        (72, 7168, 2048), (96, 1024, 16896)):
            check_case(m, n, k)


if __name__ == "__main__":
    main()
