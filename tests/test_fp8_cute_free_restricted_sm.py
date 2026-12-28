"""Regression tests for Cute-Free FP8 PTPC GEMM & einsum on PPU 1.5 (SM89)."""

from contextlib import contextmanager
import os
from pathlib import Path
import re
import subprocess
import sys

try:
    import pytest
except ImportError:
    pytest = None
import torch

import deep_gemm
from deep_gemm.testing import calc_diff
from deep_gemm.utils.math import per_custom_dims_cast_to_fp8


def _is_ppu1v5() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (8, 9)


def _skip_non_ppu1v5(fn):
    return pytest.mark.skipif(not _is_ppu1v5(), reason="PPU 1.5 (SM89) only")(fn) if pytest else fn


@contextmanager
def _restore_num_sms(sms=None):
    orig_sms = deep_gemm.get_num_sms()
    try:
        if sms is not None:
            deep_gemm.set_num_sms(sms)
        yield torch.cuda.get_device_properties(0).multi_processor_count
    finally:
        deep_gemm.set_num_sms(orig_sms)


def _make_case(spec, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if spec[0] == "dense":
        _, m, n, k = spec
        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
        b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
        aq, sa = per_custom_dims_cast_to_fp8(a, (0,), keep_scale_dim=True)
        bq, sb = per_custom_dims_cast_to_fp8(b, (0,), keep_scale_dim=True)
        return (aq, sa), (bq, sb), ((aq.float() * sa) @ (bq.float() * sb).T).to(torch.bfloat16), (m, n)
    _, h, b, d, r, expr = spec
    a = torch.randn((b, h, r), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
    w = torch.randn((h, d, r), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
    aq, sa = per_custom_dims_cast_to_fp8(a, (0, 1), keep_scale_dim=True)
    wq, sw = per_custom_dims_cast_to_fp8(w, (0, 1), keep_scale_dim=True)
    ref = torch.einsum(expr, aq.float() * sa, wq.float() * sw).to(torch.bfloat16)
    return (aq, sa), (wq, sw), ref, ((b, h, d) if expr.endswith("->bhd") else (h, b, d))


def _run_case(spec, p0, p1, out):
    if spec[0] == "dense":
        deep_gemm.fp8_gemm_nt(p0, p1, out)
    else:
        deep_gemm.fp8_einsum(spec[5], p0, p1, out)


def _check_sms_sweep(specs, seed_base: int, include_full_sm: bool = True):
    with _restore_num_sms() as phys_sms:
        sms_list = sorted({1, 6, 15, min(33, phys_sms - 1)} | ({phys_sms} if include_full_sm else set()))
        for idx, spec in enumerate(specs):
            p0, p1, ref, shape = _make_case(spec, seed_base + idx)
            out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
            for sms in sms_list:
                deep_gemm.set_num_sms(sms)
                out.zero_()
                _run_case(spec, p0, p1, out)
                torch.cuda.synchronize()
                assert torch.isfinite(out).all() and calc_diff(out, ref) <= 1e-4, f"Fail {spec} sms={sms}"


def _check_graph_replay(sms: int, specs, seeds):
    with _restore_num_sms(sms):
        slots = []
        for idx, spec in enumerate(specs):
            p0, p1, _, shape = _make_case(spec, seeds[0] - 10 + idx)
            slots.append((spec, p0, p1, torch.empty(shape, device="cuda", dtype=torch.bfloat16)))
        launch = lambda: [_run_case(*slot) for slot in slots]

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        torch.cuda.synchronize()

        for seed in seeds:
            refs = []
            for idx, (spec, (a, sa), (b, sb), out) in enumerate(slots):
                (na, nsa), (nb, nsb), ref, _ = _make_case(spec, seed + idx * 20)
                a.copy_(na); sa.copy_(nsa); b.copy_(nb); sb.copy_(nsb)
                out.fill_(float("nan"))
                refs.append(ref)
            graph.replay(); torch.cuda.synchronize()
            g_outs = [out.clone() for *_, out in slots]
            for (_, _, _, out), g_out, ref in zip(slots, g_outs, refs):
                assert calc_diff(g_out, ref) <= 1e-4
                out.fill_(float("nan"))
            launch(); torch.cuda.synchronize()
            for (spec, _, _, out), g_out in zip(slots, g_outs):
                assert torch.equal(g_out, out), f"Graph/eager mismatch for {spec} sms={sms}"


@_skip_non_ppu1v5
def test_restricted_sm_dense_accuracy():
    shapes = [
        (32, 4608, 5120), (32, 5120, 2304), (32, 1792, 5120), (32, 5120, 8192),
        (32, 2112, 7168), (32, 8192, 512), (48, 1792, 5120), (64, 4608, 5120),
        (96, 5120, 2304), (128, 5120, 2304), (24, 4624, 5120), (32, 128, 256), (32, 1024, 128),
        # Full-SM WarpOnK=4/2 and the restricted-SM fallback.
        (1, 640, 6144), (16, 1248, 7168),
        (73, 1024, 8192), (86, 2624, 6144), (141, 3072, 7168),
    ]
    _check_sms_sweep([("dense", *s) for s in shapes], 100)
    # Wide-N short-K uses Cute-Free only under restricted SM (full SM falls back to Cutlass3).
    _check_sms_sweep([("dense", 32, 32768, 1280), ("dense", 48, 32768, 1280)], 150, include_full_sm=False)


@_skip_non_ppu1v5
def test_odd_n_and_unaligned_output_views():
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        sentinel = torch.tensor(7.0, device="cuda", dtype=torch.bfloat16)
        dense_cases = [
            (1, 65, 128), (17, 65, 256), (32, 127, 256), (33, 69, 512),
            (49, 131, 256), (65, 4609, 512), (97, 4097, 1280), (97, 4097, 2048),
            (128, 65, 256), (32, 256, 128), (9, 768, 7168), (49, 1232, 5120),
        ]
        for idx, (m, n, k) in enumerate(dense_cases):
            ap, bp, ref, _ = _make_case(("dense", m, n, k), 600 + idx)
            guard = torch.full((m + 1, n), 7.0, device="cuda", dtype=torch.bfloat16)
            deep_gemm.fp8_gemm_nt(ap, bp, guard[:m]); torch.cuda.synchronize()
            assert torch.isfinite(guard[:m]).all() and calc_diff(guard[:m], ref) <= 1e-4 and torch.all(guard[m] == sentinel)

            flat = torch.full((m * n + 2,), 7.0, device="cuda", dtype=torch.bfloat16)
            view = flat[1 : 1 + m * n].view(m, n)
            assert view.is_contiguous() and (view.data_ptr() % 4 == 2)
            deep_gemm.fp8_gemm_nt(ap, bp, view); torch.cuda.synchronize()
            assert torch.isfinite(view).all() and calc_diff(view, ref) <= 1e-4
            assert flat[0].item() == sentinel.item() and flat[1 + m * n].item() == sentinel.item()

        (a, sa), b, ref, shape = _make_case(("dense", 9, 768, 7168), 670)
        strided = torch.full((9, 2), float("nan"), device="cuda", dtype=torch.float32)[:, :1]
        strided.copy_(sa)
        out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt((a, strided), b, out)
        assert torch.isfinite(out).all() and calc_diff(out, ref) <= 1e-4

        for idx, expr in enumerate(("bhr,hdr->bhd", "bhr,hdr->hbd")):
            for h, b, d, r in ((3, 17, 65, 128), (5, 33, 129, 256), (4, 150, 129, 256), (8, 32, 64, 128)):
                spec = ("einsum", h, b, d, r, expr)
                ap, wp, ref, shape = _make_case(spec, 700 + idx * 10 + d)
                out = torch.full(shape, float("nan"), device="cuda", dtype=torch.bfloat16)
                _run_case(spec, ap, wp, out); torch.cuda.synchronize()
                assert torch.isfinite(out).all() and calc_diff(out, ref) <= 1e-4, f"Fail {spec}"


@_skip_non_ppu1v5
def test_restricted_sm_einsum_accuracy():
    specs = [
        ("einsum", h, m, n, k, expr)
        for expr in ("bhr,hdr->bhd", "bhr,hdr->hbd")
        for h, m, n, k in (
            (8, 32, 1024, 4096),
            (16, 32, 512, 1024),
            (8, 96, 1024, 4096),
            (8, 128, 1024, 4096),
            (8, 193, 257, 4096),
        )
    ]
    _check_sms_sweep(specs, 200)


@_skip_non_ppu1v5
def test_restricted_sm_cuda_graph_replay():
    _check_graph_replay(6, [("dense", 32, 4608, 5120), ("dense", 32, 5120, 2304)], (310, 311, 312))


@_skip_non_ppu1v5
def test_full_sm_and_batched_graph_replay_updated_inputs():
    phys_sms = torch.cuda.get_device_properties(0).multi_processor_count
    _check_graph_replay(
        phys_sms,
        [("dense", 9, 768, 7168), ("dense", 48, 1792, 5120),
         ("dense", 33, 4096, 336), ("dense", 97, 5120, 288),  # Three BK128 loads with partial tails.
         ("dense", 33, 4096, 240), ("dense", 97, 7504, 336),  # Partial BK64 loads with and without refill.
         ("dense", 16, 7168, 128), ("dense", 16, 7168, 256),  # Same kernel with one or two K tiles.
         ("dense", 53, 8192, 1536),  # Seven resident BN32 CTAs.
         ("dense", 38, 4096, 640), ("dense", 45, 4080, 768),  # Five-stage drain with zero or one refill.
         ("dense", 48, 4096, 1536),  # Wrap the same six-warp pipeline.
         ("dense", 1, 1024, 16384),  # Reuse the WarpOnK kernel across three full pipeline wraps.
         ("dense", 65, 2512, 1024), ("dense", 97, 4096, 1536),  # Two resident BN64 CTAs.
         ("dense", 45, 65440, 1408),  # Two-stage BF16x4 stores with M and N tails.
         ("dense", 111, 33280, 1536), ("dense", 117, 33280, 1536),  # Three-stage BF16x4, partial output tiles.
         ("dense", 86, 12288, 6144),  # Preloaded row/column scales and a partial N tile.
         ("dense", 102, 32768, 1280), ("dense", 120, 32768, 1280),  # Three-stage prefetch with one or two warp rows.
         ("einsum", 8, 32, 1024, 4096, "bhr,hdr->bhd"), ("einsum", 8, 32, 128, 512, "bhr,hdr->hbd")],
        (810, 811, 812),
    )


@_skip_non_ppu1v5
def test_two_stream_coresidency_both_directions():
    with _restore_num_sms() as phys_sms:
        small_sms, large_sms = 6, phys_sms - 6
        a13, b13, ref13, s13 = _make_case(("dense", 32, 4608, 5120), 401)
        a2, b2, ref2, s2 = _make_case(("dense", 32, 5120, 2304), 402)
        ap, bp, refp, sp = _make_case(("dense", 32, 5120, 8192), 403)
        ag = torch.randn((32, 5120), device="cuda", dtype=torch.bfloat16) * 0.25
        bg = torch.randn((384, 5120), device="cuda", dtype=torch.bfloat16) * 0.25
        ref_g = (ag.float() @ bg.float().T).to(torch.bfloat16)
        o13, o2, op, og = [torch.empty(s, device="cuda", dtype=torch.bfloat16) for s in (s13, s2, sp, (32, 384))]

        s_a, s_b = torch.cuda.Stream(), torch.cuda.Stream()
        s_a.wait_stream(torch.cuda.current_stream()); s_b.wait_stream(torch.cuda.current_stream())
        for _ in range(20):
            with torch.cuda.stream(s_a):
                deep_gemm.set_num_sms(small_sms); deep_gemm.fp8_gemm_nt(a13, b13, o13); deep_gemm.fp8_gemm_nt(a2, b2, o2)
            with torch.cuda.stream(s_b):
                deep_gemm.set_num_sms(large_sms); deep_gemm.fp8_gemm_nt(ap, bp, op)
        torch.cuda.synchronize()
        assert calc_diff(o13, ref13) <= 1e-4 and calc_diff(o2, ref2) <= 1e-4 and calc_diff(op, refp) <= 1e-4

        for _ in range(20):
            with torch.cuda.stream(s_a):
                deep_gemm.set_num_sms(small_sms); deep_gemm.bf16_gemm_nt(ag, bg, og)
            with torch.cuda.stream(s_b):
                deep_gemm.set_num_sms(large_sms); deep_gemm.fp8_gemm_nt(a13, b13, o13)
        torch.cuda.synchronize()
        assert calc_diff(og, ref_g) <= 1e-3 and calc_diff(o13, ref13) <= 1e-4


@_skip_non_ppu1v5
def test_restricted_sm_grid_occupancy_and_compile_only():
    script = str(Path(__file__).resolve())
    env = {**os.environ, "show_log": "1", "PPU_LIB_SHOW_PARAMS": "1"}
    env.pop("HGGC_WARM_UP", None)
    out = subprocess.run([sys.executable, "-P", "-u", script, "--probe-show-log"], env=env, capture_output=True, text=True, check=True).stdout
    pat = re.compile(
        r"\[(DenseGemm_FP8_CuteFree|BatchDenseGemm_FP8_CuteFree):\]\s*"
        r"group:(\d+), problem:\[(\d+), (\d+), (\d+)\]\s*"
        r"num_sms:(\d+), max_active_tb_num:(\d+), grid:(\d+), np:(\d+), policy:(\d+)\s*"
        r"ThreadblockShape\[(\d+), (\d+), (\d+)\]",
        re.MULTILINE,
    )
    recs = {(m[1], int(m[4]), int(m[5]), int(m[6])): tuple(map(int, (m[2], m[7], m[8], m[9], m[10], m[12]))) for m in pat.finditer(out)}
    assert len(recs) >= 5, f"Expected >=5 Cute-Free show_log records:\n{out}"

    phys_sms = torch.cuda.get_device_properties(0).multi_processor_count
    for kind, n, k in (("DenseGemm_FP8_CuteFree", 4608, 5120), ("DenseGemm_FP8_CuteFree", 5120, 2304), ("BatchDenseGemm_FP8_CuteFree", 1024, 4096)):
        g, occ, grid, np_, pol, bn = recs[(kind, n, k, 6)]
        assert np_ == 0 and pol == 3 and occ >= 2 and grid == min(g * ((n + bn - 1) // bn), 6 * occ)
    for n, k in ((4608, 5120), (5120, 2304)):
        _, _, grid, np_, _, bn = recs[("DenseGemm_FP8_CuteFree", n, k, phys_sms)]
        assert np_ == 1 and grid == (n + bn - 1) // bn
    assert "DenseGemm,data_type:fp8," in out and "quant_type:channel" in out and "BatchGemm,data_type:fp8," in out and "expr:bhr,hdr->bhd" in out

    env_wu = {**env, "HGGC_WARM_UP": "1"}; env_wu.pop("PPU_LIB_SHOW_PARAMS", None)
    subprocess.run([sys.executable, "-P", "-u", script, "--probe-show-log"], env=env_wu, capture_output=True, text=True, check=True)


@_skip_non_ppu1v5
def test_dense_fallback_strided_lhs_scales():
    from deep_gemm.utils import SMEM_CONFIG_UNUSED

    # Force CUTLASS3 regardless of the default tile policy.
    cfg = (torch.cuda.get_device_properties(0).multi_processor_count, 64, 64, 128, 32, 32, 2, SMEM_CONFIG_UNUSED)
    for k in (256, 5120):
        (a, sa), b, ref, shape = _make_case(("dense", 32, 256, k), 950 + k)
        scales = sa.new_full((len(sa), 2), float("nan"))
        scales[:, :1].copy_(sa)
        out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt((a, scales[:, :1]), b, out, configs=cfg)
        assert torch.isfinite(out).all() and calc_diff(out, ref) <= 1e-4


@_skip_non_ppu1v5
def test_fallback_contracts():
    from deep_gemm.utils import SMEM_CONFIG_UNUSED

    deep_gemm.fp8_gemm_nt(
        (torch.empty((0, 256), device="cuda", dtype=torch.float8_e4m3fn), torch.empty((0, 1), device="cuda", dtype=torch.float32)),
        (torch.empty((128, 256), device="cuda", dtype=torch.float8_e4m3fn), torch.empty((128, 1), device="cuda", dtype=torch.float32)),
        torch.empty((0, 128), device="cuda", dtype=torch.bfloat16),
    )
    for idx, (cfg, k) in enumerate(((None, 192), ((torch.cuda.get_device_properties(0).multi_processor_count, 64, 64, 128, 32, 32, 2, SMEM_CONFIG_UNUSED), 256))):
        ap, bp, ref, shape = _make_case(("dense", 32, 128 if cfg is None else 256, k), 901 + idx)
        out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt(ap, bp, out, configs=cfg); torch.cuda.synchronize()
        assert calc_diff(out, ref) <= 1e-4
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        for idx, spec in enumerate((
            ("dense", 32, 32768, 1280),
            ("dense", 96, 8192, 4096),
            ("einsum", 8, 256, 256, 4096, "bhr,hdr->bhd"),
        )):
            ap, bp, ref, shape = _make_case(spec, 920 + idx)
            out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
            _run_case(spec, ap, bp, out); torch.cuda.synchronize()
            assert calc_diff(out, ref) <= 1e-4, f"Fallback accuracy fail {spec}"
    # Verify dense c.has_value() falls back to the existing Cutlass3 path instead of Cute-Free.
    script = str(Path(__file__).resolve())
    env = {**os.environ, "show_log": "1"}
    env.pop("HGGC_WARM_UP", None)
    c_out = subprocess.run([sys.executable, "-P", "-u", script, "--probe-c-fallback"], env=env, capture_output=True, text=True, check=True).stdout
    assert "[DenseGemm_INT8:]" in c_out and "[DenseGemm_FP8_CuteFree:]" not in c_out, f"c.has_value() did not fall back to Cutlass3:\n{c_out}"


def _run_probe_show_log():
    with _restore_num_sms() as phys_sms:
        for sms in (6, phys_sms):
            deep_gemm.set_num_sms(sms)
            for spec in (("dense", 32, 4608, 5120), ("dense", 32, 5120, 2304)):
                p0, p1, _, shape = _make_case(spec, 500)
                _run_case(spec, p0, p1, torch.empty(shape, device="cuda", dtype=torch.bfloat16))
        deep_gemm.set_num_sms(6)
        spec = ("einsum", 8, 32, 1024, 4096, "bhr,hdr->bhd")
        p0, p1, _, shape = _make_case(spec, 501)
        _run_case(spec, p0, p1, torch.empty(shape, device="cuda", dtype=torch.bfloat16))
        torch.cuda.synchronize()


def _run_probe_c_fallback():
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        ap, bp, ref, shape = _make_case(("dense", 32, 4608, 5120), 930)
        c = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt(ap, bp, out, c=c); torch.cuda.synchronize()
        assert calc_diff(out, ref) <= 1e-4, "Dense c.has_value() fallback accuracy fail"


if __name__ == "__main__":
    if "--probe-show-log" in sys.argv:
        _run_probe_show_log()
    elif "--probe-c-fallback" in sys.argv:
        _run_probe_c_fallback()
    elif pytest is not None:
        raise SystemExit(pytest.main([__file__, "-v", "-s"]))
    elif _is_ppu1v5():
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                print(f"RUN  {name} ...", flush=True)
                fn()
                print(f"PASS {name}", flush=True)
