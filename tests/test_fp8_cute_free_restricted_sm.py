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


@contextmanager
def _env_value(name: str, value: str | None):
    orig = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if orig is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = orig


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
            (128, 65, 256), (32, 256, 128),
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
        [("dense", 48, 1792, 5120), ("einsum", 8, 32, 1024, 4096, "bhr,hdr->bhd"), ("einsum", 8, 32, 128, 512, "bhr,hdr->hbd")],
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


_EXTENDED_M_SHAPES = (
    (32, 4608, 4096), (32, 5120, 5120),
    (64, 4608, 5120), (64, 5120, 4096),
    (192, 2048, 4096), (192, 2560, 4096), (192, 4608, 5120), (192, 5120, 4096),
    (256, 1280, 4096), (256, 2048, 4096), (256, 2560, 5120), (256, 4608, 4096), (256, 5120, 5120),
    (384, 1280, 4096),
    (512, 1024, 4096), (512, 2048, 5120),
)

_MEDIUM_M_CONFIG_SHAPES = (
    (32, 4608, 4096), (64, 5120, 4096),
    (72, 4608, 4096), (72, 5120, 4096),
    (96, 4608, 4096), (96, 5120, 4096), (96, 5184, 4096),
    (97, 4608, 4096), (97, 5120, 4096), (97, 5184, 4096),
    (128, 4608, 5120), (128, 5120, 5120), (128, 1280, 4096), (128, 5120, 2304),
    (192, 2048, 4096), (192, 2560, 4096), (192, 4608, 5120), (192, 5120, 4096),
    (256, 1280, 4096), (256, 2048, 4096), (256, 2560, 5120), (256, 4608, 4096), (256, 5120, 5120),
    (384, 1280, 4096),
    (512, 1024, 4096), (512, 2048, 5120),
)


def _expected_env1_tile(m: int, n: int, physical_sms: int):
    bm = 96 if m <= 96 else 128
    tiles_m = (m + bm - 1) // bm
    for bn in (128, 144, 160):
        if n % bn:
            continue
        total_tiles = tiles_m * ((n + bn - 1) // bn)
        if total_tiles > physical_sms or total_tiles * 2 < physical_sms:
            continue
        wm, wn = 32, 16
        for cand in (64, 48, 32, 16):
            if bn % cand:
                continue
            if bm == 128 and bn == 128 and cand == 64:
                continue
            if (bm // wm) * (bn // cand) >= 8 or cand == 16:
                wn = cand
                break
        return (bm, bn, wm, wn)
    return None


@_skip_non_ppu1v5
def test_medium_m_env_toggle_accuracy():
    shapes = [
        (m, n, k)
        for m in (72, 96, 128)
        for n in (4608, 5120, 2560, 3072)
        for k in (4096, 5120)
    ]
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        for idx, (m, n, k) in enumerate(shapes):
            p0, p1, ref, shape = _make_case(("dense", m, n, k), 1000 + idx)
            outs = {}
            for env_value in (None, "0", "1"):
                label = "default" if env_value is None else env_value
                with _env_value("DG_FP8_CUTE_FREE_MED_M", env_value):
                    out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
                    deep_gemm.fp8_gemm_nt(p0, p1, out)
                    torch.cuda.synchronize()
                assert torch.isfinite(out).all(), f"Non-finite output {m}x{n}x{k} env={label}"
                assert calc_diff(out, ref) <= 1e-4, f"Accuracy fail {m}x{n}x{k} env={label}"
                outs[label] = out
            assert calc_diff(outs["default"], outs["0"]) <= 1e-4, f"Default/env=0 mismatch {m}x{n}x{k}"
            assert calc_diff(outs["1"], outs["0"]) <= 1e-4, f"Env mode mismatch {m}x{n}x{k}"


@_skip_non_ppu1v5
def test_extended_m_hardware_gate_accuracy():
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        for idx, (m, n, k) in enumerate(_EXTENDED_M_SHAPES):
            p0, p1, ref, shape = _make_case(("dense", m, n, k), 1400 + idx)
            outs = {}
            for env_value in (None, "0", "1"):
                label = "default" if env_value is None else env_value
                with _env_value("DG_FP8_CUTE_FREE_MED_M", env_value):
                    out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
                    deep_gemm.fp8_gemm_nt(p0, p1, out)
                    torch.cuda.synchronize()
                assert torch.isfinite(out).all(), f"Non-finite output {m}x{n}x{k} env={label}"
                assert calc_diff(out, ref) <= 1e-4, f"Accuracy fail {m}x{n}x{k} env={label}"
                outs[label] = out
            assert calc_diff(outs["default"], outs["0"]) <= 1e-4, f"Default/env=0 mismatch {m}x{n}x{k}"
            assert calc_diff(outs["1"], outs["0"]) <= 1e-4, f"Env mode mismatch {m}x{n}x{k}"


@_skip_non_ppu1v5
def test_extended_m_bn_ladder_full_and_restricted_sm():
    specs = [
        ("dense", 96, 5184, 4096), ("dense", 96, 5184, 5120),
        ("dense", 97, 5184, 4096), ("dense", 97, 5184, 5120),
        ("dense", 96, 5120, 4096), ("dense", 96, 5120, 5120),
        ("dense", 97, 5120, 4096), ("dense", 97, 5120, 5120),
        ("dense", 97, 4608, 4096), ("dense", 97, 4608, 5120),
        ("dense", 128, 4608, 5120),
    ]
    with _env_value("DG_FP8_CUTE_FREE_MED_M", "1"):
        _check_sms_sweep(specs, 1600)


@_skip_non_ppu1v5
def test_medium_m_narrow_n_fallback_and_short_k():
    shapes = (
        (72, 1280, 4096), (128, 1280, 5120),
        (96, 5120, 2304), (128, 5120, 2304),
    )
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        for idx, (m, n, k) in enumerate(shapes):
            p0, p1, ref, shape = _make_case(("dense", m, n, k), 1100 + idx)
            for env_value in (None, "0", "1"):
                label = "default" if env_value is None else env_value
                with _env_value("DG_FP8_CUTE_FREE_MED_M", env_value):
                    out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
                    deep_gemm.fp8_gemm_nt(p0, p1, out)
                    torch.cuda.synchronize()
                assert torch.isfinite(out).all(), f"Non-finite output {m}x{n}x{k} env={label}"
                assert calc_diff(out, ref) <= 1e-4, f"Accuracy fail {m}x{n}x{k} env={label}"


@_skip_non_ppu1v5
def test_medium_m_cuda_graph_replay():
    phys_sms = torch.cuda.get_device_properties(0).multi_processor_count
    specs = [
        ("dense", 32, 4608, 4096),
        ("dense", 64, 5120, 4096),
        ("dense", 72, 4608, 4096),
        ("dense", 96, 5120, 5120),
        ("dense", 128, 2560, 4096),
        ("dense", 192, 2560, 4096),
        ("dense", 256, 1280, 4096),
        ("dense", 256, 4608, 4096),
        ("dense", 512, 1024, 4096),
    ]
    for env_value, seeds in ((None, (1200, 1201, 1202)), ("1", (1210, 1211, 1212)), ("0", (1220, 1221, 1222))):
        with _env_value("DG_FP8_CUTE_FREE_MED_M", env_value):
            _check_graph_replay(phys_sms, specs, seeds)


@_skip_non_ppu1v5
def test_medium_m_policy_env_config_log():
    script = str(Path(__file__).resolve())
    base_env = {**os.environ, "show_log": "1"}
    base_env.pop("HGGC_WARM_UP", None)
    base_env.pop("PPU_LIB_SHOW_PARAMS", None)
    pattern = re.compile(
        r"\[(DenseGemm_FP8_CuteFree|DenseGemm_INT8):\]\s*\n"
        r"group:\d+, problem:\[(\d+), (\d+), (\d+)\]\s*\n"
        r"[^\n]*\n"
        r"ThreadblockShape\[(\d+), (\d+), (\d+)\], WarpShape\[(\d+), (\d+), (\d+)\]",
    )

    def probe(env_value: str | None):
        env = {**base_env}
        if env_value is None:
            env.pop("DG_FP8_CUTE_FREE_MED_M", None)
        else:
            env["DG_FP8_CUTE_FREE_MED_M"] = env_value
        out = subprocess.run(
            [sys.executable, "-P", "-u", script, "--probe-medium-m-config"],
            env=env, capture_output=True, text=True, check=True,
        ).stdout
        recs = {}
        for match in pattern.finditer(out):
            kind, m, n, k, bm, bn, _bk, wm, wn, _wk = match.groups()
            recs[(kind, int(m), int(n), int(k))] = (int(bm), int(bn), int(wm), int(wn))
        return recs, out

    recs_default, out_default = probe(None)
    recs_on, out_on = probe("1")
    recs_off, _ = probe("0")
    cute_free = "DenseGemm_FP8_CuteFree"
    cutlass = "DenseGemm_INT8"
    phys_sms = torch.cuda.get_device_properties(0).multi_processor_count

    assert recs_default == recs_off, f"Default config differs from explicit env=0:\n{out_default}"

    for m, n, k in (
        (96, 4608, 4096), (96, 5120, 4096), (96, 5184, 4096),
        (97, 4608, 4096), (97, 5120, 4096), (97, 5184, 4096),
        (128, 4608, 5120), (128, 5120, 5120), (128, 1280, 4096),
        (256, 4608, 4096),
    ):
        expected = _expected_env1_tile(m, n, phys_sms)
        if expected is None:
            assert (cute_free, m, n, k) not in recs_on, f"env=1 unexpected cute-free hit {m}x{n}:\n{out_on}"
            assert (cutlass, m, n, k) in recs_on, f"env=1 missing Cutlass3 fallback {m}x{n}:\n{out_on}"
        else:
            assert recs_on.get((cute_free, m, n, k)) == expected, \
                f"medium-M env=1 mismatch {m}x{n}: expected {expected}:\n{out_on}"
    assert recs_on.get((cute_free, 128, 5120, 2304)) == (128, 64, 32, 32), f"short-K path changed:\n{out_on}"

    for mode, recs in (("default", recs_default), ("0", recs_off)):
        for m, n, k in (
            (72, 4608, 4096), (128, 5120, 5120), (128, 1280, 4096),
            (192, 2048, 4096), (256, 1280, 4096), (256, 4608, 4096),
        ):
            assert (cute_free, m, n, k) not in recs, f"env={mode} did not skip extended-M cute-free: {m}x{n}x{k}"
            assert (cutlass, m, n, k) in recs, f"env={mode} did not fall back to Cutlass3: {m}x{n}x{k}"
        assert recs.get((cute_free, 128, 5120, 2304)) == (128, 64, 32, 32), f"env={mode} changed short-K path"

    for m, n, k in ((32, 4608, 4096), (64, 5120, 4096)):
        keys = [(kind, m, n, k) for kind in (cute_free, cutlass)]
        assert any(key in recs_default for key in keys)
        assert all(recs_default.get(key) == recs_on.get(key) == recs_off.get(key) for key in keys)

    for m, n, k in _MEDIUM_M_CONFIG_SHAPES:
        if m <= 64 or (m == 128 and n == 5120 and k == 2304):
            continue
        expected = _expected_env1_tile(m, n, phys_sms)
        if expected is None:
            assert (cute_free, m, n, k) not in recs_on, f"env=1 unexpected low hit {m}x{n}x{k}:\n{out_on}"
            assert (cutlass, m, n, k) in recs_on, f"env=1 missing Cutlass3 fallback {m}x{n}x{k}:\n{out_on}"
        else:
            assert recs_on.get((cute_free, m, n, k)) == expected, \
                f"env=1 tile mismatch {m}x{n}x{k}: expected {expected}:\n{out_on}"


def _run_probe_medium_m_config():
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        for idx, (m, n, k) in enumerate(_MEDIUM_M_CONFIG_SHAPES):
            p0, p1, _, shape = _make_case(("dense", m, n, k), 1300 + idx)
            out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
            deep_gemm.fp8_gemm_nt(p0, p1, out)
        torch.cuda.synchronize()


if __name__ == "__main__":
    if "--probe-show-log" in sys.argv:
        _run_probe_show_log()
    elif "--probe-c-fallback" in sys.argv:
        _run_probe_c_fallback()
    elif "--probe-medium-m-config" in sys.argv:
        _run_probe_medium_m_config()
    elif pytest is not None:
        raise SystemExit(pytest.main([__file__, "-v", "-s"]))
    elif _is_ppu1v5():
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                print(f"RUN  {name} ...", flush=True)
                fn()
                print(f"PASS {name}", flush=True)
