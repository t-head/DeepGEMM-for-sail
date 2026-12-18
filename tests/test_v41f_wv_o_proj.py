import os
from unittest.mock import patch

import torch

import deep_gemm
from deep_gemm.testing import bench_kineto, calc_diff
from deep_gemm.testing import test_filter as _test_filter
from utils import is_ppu1v5_device


def make_pair(shape):
    # Different scales for each row and group exercise the interleaved Wv stride.
    codes = torch.randn(shape, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    scales = torch.rand((*shape[:-1], 1), device="cuda") * 0.02 + 0.005
    return codes, scales


def split_projection(x, wv, wo, y, quantize):
    mid = torch.empty((y.shape[0], 8, 1024), device=y.device, dtype=y.dtype)
    deep_gemm.fp8_einsum("bhr,hdr->bhd", x, wv, mid, recipe=(1, 1, 4096))
    deep_gemm.fp8_gemm_nt(quantize(mid.flatten(1)), wo, y)


def torch_quantize(mid):
    values = mid.float()
    amax = values.abs().amax(dim=1, keepdim=True).clamp_min(1e-10)
    scale = amax * (1.0 / 448.0)
    inverse = 448.0 / amax
    codes = (values * inverse).clamp(-448, 448).to(torch.float8_e4m3fn)
    return codes, scale


@torch.inference_mode()
def check_projection(m, *, graph=False, check_accuracy=True, benchmark=False):
    op = deep_gemm.experimental.v41f_wv_o_proj
    wv, wo = make_pair((8, 1024, 4096)), make_pair((5120, 8192))
    if graph and m == 0:
        raise ValueError("Graph coverage requires nonempty input")

    def prepare():
        x = make_pair((m, 8, 4096))
        if m > 1:
            # Keep a nonzero last row to exercise partial tiles.
            x[1][-2].zero_()
        # Pass the active slice of a caller-owned capacity buffer.
        storage = torch.full((m + 1, 5120), 7, device="cuda", dtype=torch.bfloat16)
        y = storage[:m]
        out = torch.empty_like(y)
        assert op(x, wv, wo, y) is None
        return x, storage, y, out

    def check(x, storage, out):
        assert torch.all(storage[m:] == 7)
        if m:
            ref = torch.empty_like(out)
            split_projection(x, wv, wo, ref, torch_quantize)
            diff = calc_diff(out, ref)
            assert diff < 1e-5, f"M={m}, calc_diff={diff:.6g}"
        if m > 1:
            assert torch.count_nonzero(out[-2]).item() == 0

    x, storage, y, _ = prepare()
    if check_accuracy:
        check(x, storage, y)
    if benchmark and m:
        time = bench_kineto(lambda: op(x, wv, wo, y), "v41f_wv_o_proj",
                           suppress_kineto_output=True)
        print(f" > Perf (M={m}): {time * 1e6:.2f} us")
    if not (graph and check_accuracy):
        return

    graphs = []
    for _ in range(2):
        x, storage, y, out = prepare()
        eager = y.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=stream):
            op(x, wv, wo, y)
            out.copy_(y)
        graphs.append((capture, stream, x, storage, out, eager))

    for capture, stream, *_ in graphs:
        with torch.cuda.stream(stream):
            capture.replay()
    torch.cuda.synchronize()
    for capture, stream, x, storage, out, eager in graphs:
        torch.testing.assert_close(out, eager, rtol=0, atol=0)
        with torch.cuda.stream(stream):
            x[1][:, 3].mul_(0.5)
            capture.replay()
            check(x, storage, out)
            if m == 1:
                x[1].zero_()
                capture.replay()
                assert torch.count_nonzero(out).item() == 0
    torch.cuda.synchronize()


def run_checkin(args, *, check_accuracy=True, benchmark=False):
    if args["data_type"] != torch.float8_e4m3fn or args.get("quant_type", "channel") != "channel":
        raise ValueError("V41fWvOProj requires data_type:fp8 and quant_type:channel")
    if args["m"] < 0:
        raise ValueError("V41fWvOProj requires nonnegative M")
    check_projection(args["m"], check_accuracy=check_accuracy, benchmark=benchmark)


def check_input_errors():
    x = make_pair((1, 8, 4096))
    wv, wo = make_pair((8, 1024, 4096)), make_pair((5120, 8192))
    op = deep_gemm.experimental.v41f_wv_o_proj
    out = torch.empty((1, 5120), device="cuda", dtype=torch.bfloat16)
    offset = torch.empty(5121, device="cuda", dtype=out.dtype)[1:].view_as(out)
    for y, expected in ((out.float(), "invalid y"), (out[:, :-1], "invalid y"),
                        (offset, "16-byte aligned")):
        try:
            op(x, wv, wo, y)
        except RuntimeError as error:
            assert expected in str(error), str(error)
        else:
            raise AssertionError(f"Expected projection to reject output: {expected}")


@_test_filter(lambda: is_ppu1v5_device())
def test_v41f_wv_o_proj():
    torch.manual_seed(0)
    check_input_errors()
    for m in (1, 32, 33, 64, 96, 128, 161, 192, 200, 224, 225, 256, 257, 320, 352, 384, 448, 449, 479, 480,
              512, 513, 768, 769, 832, 1024, 1152, 1921, 2048, 2049, 3889, 4032, 4095, 4096, 4097, 8064,
              8192, 8193, 8448, 12288, 16384, 32768, 65536):
        graph = m in (1, 32, 64, 128, 224, 256, 257, 320, 384, 448, 480, 512, 768, 1024, 2048, 2049,
                      4096, 4097, 8192, 8448)
        check_projection(m, graph=graph)
    with patch.dict(os.environ, {"DG_V41F_WV_O_GENERAL": "1"}):
        check_projection(33)
        check_projection(225)
        check_projection(384)
        check_projection(385, graph=True)
        check_projection(3889)
        check_projection(8192)


@_test_filter(lambda: is_ppu1v5_device())
def test_v41f_wv_o_proj_m160():
    for general in ("0", "1"):
        torch.manual_seed(0)
        with patch.dict(os.environ, {"DG_V41F_WV_O_GENERAL": general}):
            check_projection(160, graph=True)


@_test_filter(lambda: is_ppu1v5_device())
def test_v41f_wv_o_proj_boundaries():
    for general in ("0", "1"):
        torch.manual_seed(0)
        with patch.dict(os.environ, {"DG_V41F_WV_O_GENERAL": general}):
            for m in (4031, 4032, 4096, 4160, 4161, 8192, 8193, 16384):
                check_projection(m)


@_test_filter(lambda: is_ppu1v5_device())
def test_v41f_wv_o_proj_boundaries_graph():
    for general in ("0", "1"):
        torch.manual_seed(0)
        with patch.dict(os.environ, {"DG_V41F_WV_O_GENERAL": general}):
            for m in (4096, 4161, 16384):
                check_projection(m, graph=True)


if __name__ == "__main__":
    test_v41f_wv_o_proj()
    test_v41f_wv_o_proj_m160()
    test_v41f_wv_o_proj_boundaries()
    test_v41f_wv_o_proj_boundaries_graph()
