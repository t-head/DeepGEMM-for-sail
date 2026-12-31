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


# 352 threads copy 528 column scales in two passes. The last CTA has 416 valid columns.
_WIDE_SCALE_PANEL = (102, 20480, 4096)
_SMALL_M_PANELS = (
    ("dense", 64, 2560, 80), ("dense", 28, 7168, 2112),
    ("dense", 7, 16384, 960), ("dense", 28, 16384, 1024),
    ("dense", 65, 128, 192), ("dense", 128, 4096, 976),
    ("dense", 112, 10240, 4352), ("dense", *_WIDE_SCALE_PANEL),
)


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


def _check_sms_sweep(specs, seed_base: int):
    with _restore_num_sms() as phys_sms:
        sms_list = sorted({1, 6, 15, min(33, phys_sms - 1), phys_sms})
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
        # Full-SM WarpOnK=4 with BN16/32 and the restricted-SM fallback.
        (1, 160, 5120), (16, 608, 6144),
        (1, 640, 6144), (16, 1248, 7168),
        (73, 1024, 8192), (86, 2624, 6144), (141, 3072, 7168),
        (32, 32768, 1280), (48, 32768, 1280),
    ]
    _check_sms_sweep([("dense", *s) for s in shapes], 100)


@_skip_non_ppu1v5
def test_odd_n_and_unaligned_output_views():
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        sentinel = torch.tensor(7.0, device="cuda", dtype=torch.bfloat16)
        dense_cases = [
            (1, 65, 128), (17, 65, 256), (32, 127, 256), (33, 69, 512),
            (49, 131, 256), (65, 4609, 512), (97, 4097, 1280), (97, 4097, 2048),
            (128, 65, 256), (32, 256, 128), (9, 768, 7168), (49, 1232, 5120),
            (7, 65, 80), (127, 65, 80),  # Partial K and one column past a BN64 boundary.
            (224, 2048, 4352), (129, 129, 256), (256, 257, 80),  # Medium panels and partial K.
            (224, 10240, 4352),  # Last warp has four complete 16-column fragments.
            (257, 129, 256),  # CUTLASS3 must also support scalar BF16 stores.
            (62, 32768, 1280),  # Full warp spans in a partial wide N tile.
            _WIDE_SCALE_PANEL,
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

        # A partial K tile under an SM cap must still use scalar-safe output stores.
        with _restore_num_sms(6):
            for n in (5120, 5121):
                ap, bp, ref, shape = _make_case(("dense", 56, n, 576), 660 + n)
                flat = torch.full((56 * n + 2,), 7.0, device="cuda", dtype=torch.bfloat16)
                view = flat[1:-1].view(shape)
                deep_gemm.fp8_gemm_nt(ap, bp, view)
                torch.cuda.synchronize()
                assert calc_diff(view, ref) <= 1e-4 and flat[0] == sentinel and flat[-1] == sentinel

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
         ("dense", 32, 128, 192), *_SMALL_M_PANELS,
         ("dense", 7, 2560, 64),  # Two warps, one half-full BK128 load.
         ("dense", 7, 16384, 640), ("dense", 7, 16384, 896),  # Half-full final BK256 load.
         ("dense", 14, 16384, 960), ("dense", 28, 1152, 1536),  # Three CTAs and a full BK256 prologue.
         ("dense", 14, 33792, 7168), ("dense", 14, 6400, 7168),
         ("dense", 28, 5120, 448), ("dense", 56, 5120, 576),  # Four stages, with and without refill.
         ("dense", 56, 16640, 1088),  # Two BN224 panels with a partial K step.
         ("dense", 28, 8448, 4352), ("dense", 56, 4352, 8192),  # One panel per CU with M and N tails.
         ("dense", 38, 4096, 640), ("dense", 45, 4080, 768),  # Five-stage drain with zero or one refill.
         ("dense", 48, 4096, 1536),  # Wrap the same six-warp pipeline.
         ("dense", 7, 384, 6144), ("dense", 1, 1024, 16384),  # Both WarpOnK grids across pipeline wraps.
         ("dense", 65, 2512, 1024), ("dense", 97, 4096, 1536),  # Two resident BN64 CTAs.
         ("dense", 102, 3072, 256), ("dense", 120, 7168, 4224),  # Packed rows, full and partial K.
         ("dense", 102, 2048, 2560), ("dense", 120, 2112, 4096),
         ("dense", 120, 2112, 8192),  # A single M tile and a long BK256 loop.
         ("dense", 102, 1280, 6144), ("dense", 102, 1280, 2880),  # BK512 drain, full and partial K.
         ("dense", 120, 1280, 2880), ("dense", 86, 1280, 2576),  # Two-stage drain and a partial MMA pair.
         ("dense", 112, 16384, 960), ("dense", 73, 16384, 1280),  # Single-CTA panels with a partial N tile.
         ("dense", 14, 4352, 4096), ("dense", 120, 8192, 1280),
         ("dense", 56, 8448, 4352), ("dense", 45, 16384, 1280),  # Scales in the drained ring.
         ("dense", 62, 2048, 7168), ("dense", 56, 4352, 4096),  # Two fragments per warp.
         ("dense", 120, 1280, 4096),  # Four warps and multiple M swizzle groups.
         ("dense", 102, 12288, 4096), ("dense", 73, 1024, 2048),
         ("dense", 120, 1536, 7168), ("dense", 102, 2320, 4096),  # Persistent BK256, full and partial N warps.
         ("dense", 86, 3328, 7168),  # Five stages and two warp columns.
         ("dense", 112, 4096, 1280),  # Four stages with two BM128 CTAs per CU.
         ("dense", 45, 65440, 1408),  # Two-stage BF16x4 stores with M and N tails.
         ("dense", 111, 33280, 1536), ("dense", 117, 33280, 1536),  # Three-stage BF16x4, partial output tiles.
         ("dense", 86, 12288, 6144), ("dense", 73, 7168, 4224),  # Tall warps with N and K tails.
         ("dense", 86, 768, 1536), ("dense", 120, 1024, 1536),  # Split M on underfilled grids.
         ("dense", 112, 8192, 4352), ("dense", 112, 8448, 4352),  # 64x32 warps with M and N tails.
         ("dense", 112, 9152, 4352),  # Stage scales in the released A/B slots on a partial BN240 tile.
         ("dense", 224, 9152, 4352),  # Two warp rows with packed stores.
         ("dense", 197, 5120, 384), ("dense", 197, 5120, 512),  # Preserve slot 0 for next-tile loads.
         ("dense", 193, 400, 5632), ("dense", 272, 1536, 7168),  # Persistent M splits on narrow N grids.
         ("dense", 157, 6080, 768), ("dense", 192, 7232, 768),  # One M panel and a two-row ring.
         ("dense", 131, 13312, 384), ("dense", 192, 16384, 1280),  # Wide grids limited by residency.
         ("dense", 161, 16384, 960),  # Merge a split M tile at BK64.
         ("dense", 224, 16384, 960),  # Persistent CTAs need the second M tile's activation scales.
         ("dense", 141, 4640, 4096), ("dense", 141, 4656, 4096),  # Partial warp with whole output fragments.
         ("dense", 232, 1024, 8192), ("dense", 86, 1280, 4096),  # Four and six M tiles.
         ("dense", 141, 4096, 12288),  # Persistent scales with a wide warp.
         ("dense", 141, 1280, 2880), ("dense", 167, 1536, 7168),  # Three M tiles, partial and full K.
         ("dense", 197, 12288, 128),  # Two stages with register scales.
         ("dense", 257, 1152, 5120), ("dense", 289, 1136, 4352),  # Single warp column, three- and four-stage drains.
         ("dense", 705, 6240, 288), ("dense", 609, 5008, 352),  # Two-stage panels with partial N warps.
         ("dense", 232, 32768, 512), ("dense", 232, 32768, 640),  # Prefetch two slots across a ring wrap.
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
    env.pop("SAIL_DEEPGEMM_LUT_PATH", None)
    env["DG_INT8_ADAPTIVE"] = "2"  # Invalid overrides must keep automatic dispatch.
    # Finish both probes before opening a device context in the parent on exclusive cards.
    cmd = [sys.executable, "-P", "-u", script, "--probe-show-log"]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout
    env.pop("PPU_LIB_SHOW_PARAMS")
    env["HGGC_WARM_UP"] = "1"
    subprocess.run(cmd, env=env, check=True)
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
    for _, _, n, k in _SMALL_M_PANELS:
        assert ("DenseGemm_FP8_CuteFree", n, k, phys_sms) in recs, out
        if k % 128:
            assert ("DenseGemm_FP8_CuteFree", n, k, 6) not in recs, out
    assert "DenseGemm,data_type:fp8," in out and "quant_type:channel" in out and "BatchGemm,data_type:fp8," in out and "expr:bhr,hdr->bhd" in out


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
    explicit = (torch.cuda.get_device_properties(0).multi_processor_count, 64, 64, 128, 32, 32, 2, SMEM_CONFIG_UNUSED)
    for idx, (m, n, k, cfg) in enumerate(((129, 128, 192, None), (32, 256, 256, explicit))):
        ap, bp, ref, shape = _make_case(("dense", m, n, k), 901 + idx)
        out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt(ap, bp, out, configs=cfg); torch.cuda.synchronize()
        assert calc_diff(out, ref) <= 1e-4
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        for idx, spec in enumerate((
            ("dense", 96, 8192, 4096),  # Built-in LUT takes priority over the default panel.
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
    env.pop("SAIL_DEEPGEMM_LUT_PATH", None)
    c_out = subprocess.run([sys.executable, "-P", "-u", script, "--probe-c-fallback"], env=env, capture_output=True, text=True, check=True).stdout
    assert "[DenseGemm_INT8:]" in c_out and "[DenseGemm_FP8_CuteFree:]" not in c_out, f"c.has_value() did not fall back to Cutlass3:\n{c_out}"


def _run_probe_show_log():
    with _restore_num_sms() as phys_sms:
        for sms in (6, phys_sms):
            deep_gemm.set_num_sms(sms)
            for spec in (("dense", 32, 4608, 5120), ("dense", 32, 5120, 2304), *_SMALL_M_PANELS):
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
    (273, 1024, 3072), (273, 1024, 16384), (384, 1280, 4096),
    (512, 1024, 4096), (512, 2048, 5120),
    # Sparse columns and neighbouring multi-row grids.
    (102, 2880, 2048), (448, 640, 4096), (449, 640, 4096), (408, 640, 2560),
)

_MEDIUM_M_CONFIG_SHAPES = (
    (32, 4608, 4096), (64, 5120, 4096),
    (72, 4608, 4096), (72, 5120, 4096), (72, 5184, 512),
    (96, 4608, 4096), (96, 5120, 4096), (96, 5184, 4096), (96, 5184, 1024),
    (97, 4608, 4096), (97, 5120, 4096), (97, 5184, 4096),
    (97, 2560, 1536), (97, 2560, 4096),
    (128, 4608, 5120), (128, 5120, 5120), (128, 1280, 4096), (128, 5120, 2304),
    (128, 2560, 4096),
    (129, 1280, 4096), (129, 2560, 4096),
    (192, 2048, 4096), (192, 2560, 4096), (192, 4608, 5120), (192, 5120, 4096),
    (224, 1280, 4096), (224, 2048, 4352),
    (256, 1280, 4096), (256, 2048, 4096), (256, 2560, 5120), (256, 4608, 4096), (256, 5120, 5120),
    (320, 1024, 4096), (320, 1280, 4096),
    (273, 1024, 3072), (273, 1024, 16384), (384, 1280, 4096),
    (512, 1024, 4096), (512, 2048, 5120), (512, 1280, 5120),
    (640, 1024, 4096), (768, 1280, 5120),
    (73, 2880, 2048), (86, 2880, 2048), (102, 2880, 2048), (120, 2880, 2048),
    (102, 2880, 4096), (120, 2880, 4096),
    (448, 640, 4096), (449, 640, 4096), (408, 640, 2560), (480, 640, 2560),
    (449, 768, 7168), (448, 768, 4096), (512, 640, 4096), (448, 512, 4096),
)


@_skip_non_ppu1v5
def test_medium_m_auto_selection_accuracy():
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
            out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
            deep_gemm.fp8_gemm_nt(p0, p1, out)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all(), f"Non-finite output {m}x{n}x{k}"
            assert calc_diff(out, ref) <= 1e-4, f"Accuracy fail {m}x{n}x{k}"


@_skip_non_ppu1v5
def test_extended_m_hardware_gate_accuracy():
    with _restore_num_sms() as phys_sms:
        deep_gemm.set_num_sms(phys_sms)
        for idx, (m, n, k) in enumerate(_EXTENDED_M_SHAPES):
            p0, p1, ref, shape = _make_case(("dense", m, n, k), 1400 + idx)
            out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
            deep_gemm.fp8_gemm_nt(p0, p1, out)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all(), f"Non-finite output {m}x{n}x{k}"
            assert calc_diff(out, ref) <= 1e-4, f"Accuracy fail {m}x{n}x{k}"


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
            out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
            deep_gemm.fp8_gemm_nt(p0, p1, out)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all(), f"Non-finite output {m}x{n}x{k}"
            assert calc_diff(out, ref) <= 1e-4, f"Accuracy fail {m}x{n}x{k}"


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
        ("dense", 224, 2048, 4352),
        ("dense", 256, 1280, 4096),
        ("dense", 256, 4608, 4096),
        ("dense", 512, 1024, 4096),
    ]
    _check_graph_replay(phys_sms, specs, (1200, 1201, 1202))


@_skip_non_ppu1v5
def test_medium_m_policy_auto_config_log():
    script = str(Path(__file__).resolve())
    env = {**os.environ, "show_log": "1"}
    env.pop("HGGC_WARM_UP", None)
    env.pop("PPU_LIB_SHOW_PARAMS", None)
    env.pop("DG_INT8_ADAPTIVE", None)
    env.pop("DG_FP8_CHANNELWISE_PROMOTION", None)
    # An external runtime LUT would override heuristic tile selection and break
    # the config assertions below (see tests/test_bf16_buffered_output.py).
    env.pop("SAIL_DEEPGEMM_LUT_PATH", None)
    pattern = re.compile(
        r"\[(DenseGemm_FP8_CuteFree|DenseGemm_INT8):\]\s*\n"
        r"group:\d+, problem:\[(\d+), (\d+), (\d+)\]\s*\n"
        r"[^\n]*\n"
        r"ThreadblockShape\[(\d+), (\d+), (\d+)\], WarpShape\[(\d+), (\d+), (\d+)\]",
    )

    out = subprocess.run(
        [sys.executable, "-P", "-u", script, "--probe-medium-m-config"],
        env=env, capture_output=True, text=True, check=True,
    ).stdout
    recs = {}
    cute_free = "DenseGemm_FP8_CuteFree"
    cutlass = "DenseGemm_INT8"
    phys_sms = torch.cuda.get_device_properties(0).multi_processor_count
    for match in pattern.finditer(out):
        kind, *dims = match.groups()
        m, n, k, bm, bn, bk, wm, wn, wk = map(int, dims)
        shape = (m, n, k)
        assert shape not in recs, f"duplicate launch for {shape}"
        recs[shape] = (kind, bm, bn, wm, wn)
        if phys_sms == 39 and shape == (224, 2048, 4352):
            assert kind == cute_free and bk == wk == 256, match.group()
        if kind == cute_free:
            assert bm % wm == bn % wn == bk % wk == 0
            assert 1 <= (bm // wm) * (bn // wn) * (bk // wk) <= 32
    for shape in _MEDIUM_M_CONFIG_SHAPES:
        assert shape in recs, f"missing launch for {shape}"
        if shape[0] <= 256:
            assert recs[shape][0] == cute_free
        elif shape[0] > 512:
            assert recs[shape][0] == cutlass

    # Check actual dispatch without duplicating the cost model in Python.
    if phys_sms == 39:
        assert recs[128, 5120, 2304] == (cute_free, 128, 64, 32, 32)
        assert recs[273, 1024, 3072] == (cute_free, 128, 128, 32, 32)
        assert recs[273, 1024, 16384][0] == cutlass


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
