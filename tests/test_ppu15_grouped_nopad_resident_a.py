"""Regression checks for PPU0015 A8W8 per-channel MGroupedNoPad Resident-A engine."""
import contextlib
import os
import subprocess
import sys
import tempfile

import torch
import deep_gemm


@contextlib.contextmanager
def capture_c_stdout():
    """Capture C-level printf output written to file descriptor 1."""
    sys.stdout.flush()
    saved_fd = os.dup(1)
    tmp = tempfile.TemporaryFile(mode="w+b")
    try:
        os.dup2(tmp.fileno(), 1)
        yield tmp
    finally:
        sys.stdout.flush()
        os.dup2(saved_fd, 1)
        os.close(saved_fd)


def read_captured(tmp) -> str:
    tmp.seek(0)
    data = tmp.read().decode("utf-8", errors="replace")
    tmp.close()
    return data


def calc_cos_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x64 = x.double()
    y64 = y.double()
    denom = (x64 * x64 + y64 * y64).sum().item()
    return 1.0 - (2.0 * (x64 * y64).sum().item()) / denom if denom > 0.0 else 0.0


def ref_nopad_fp32(a, sa, b, sb, m_rows):
    m, _ = a.shape
    _, n, _ = b.shape
    ref = torch.zeros((m, n), dtype=torch.float32, device=a.device)
    off = 0
    for eid, cnt in enumerate(m_rows.cpu().tolist()):
        if cnt <= 0:
            continue
        ai = a[off:off + cnt].float()
        sai = sa[off:off + cnt]
        bi = b[eid].float()
        sbi = sb[eid].t()
        ref[off:off + cnt] = (ai @ bi.t()) * sai * sbi
        off += cnt
    return ref


def make_inputs(rows, n, k, dtype, seed, device):
    m = sum(rows)
    e = len(rows)
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    if dtype == torch.float8_e4m3fn:
        a = (torch.randn((m, k), device=device, generator=g) * 0.5).to(torch.float8_e4m3fn)
        b = (torch.randn((e, n, k), device=device, generator=g) * 0.5).to(torch.float8_e4m3fn)
        sa = torch.rand((m, 1), device=device, generator=g) * 0.1 + 0.05
        sb = torch.rand((e, n, 1), device=device, generator=g) * 0.1 + 0.05
    else:
        a = torch.randint(-64, 65, (m, k), device=device, generator=g, dtype=torch.int8)
        b = torch.randint(-64, 65, (e, n, k), device=device, generator=g, dtype=torch.int8)
        sa = torch.rand((m, 1), device=device, generator=g) * 0.02 + 0.01
        sb = torch.rand((e, n, 1), device=device, generator=g) * 0.02 + 0.01
    m_rows = torch.tensor(rows, dtype=torch.int32, device=device)
    m_idx = torch.repeat_interleave(torch.arange(e, dtype=torch.int32, device=device), m_rows)
    return a, sa, b, sb, m_idx, m_rows


def invoke_nopad(dtype, a, sa, b, sb, out, m_idx, m_rows=None, configs=None):
    fn = (
        deep_gemm.m_grouped_fp8_gemm_nt_nopad
        if dtype == torch.float8_e4m3fn
        else deep_gemm.m_grouped_int8_gemm_nt_nopad
    )
    kwargs = {}
    if m_rows is not None:
        kwargs["m_rows"] = m_rows
    if configs is not None:
        kwargs["configs"] = configs
    fn((a, sa), (b, sb), out, m_idx, **kwargs)
    torch.cuda.synchronize()


def run_with_log(fn):
    old = os.environ.get("show_log")
    os.environ["show_log"] = "1"
    try:
        with capture_c_stdout() as tmp:
            fn()
        return read_captured(tmp)
    finally:
        if old is None:
            os.environ.pop("show_log", None)
        else:
            os.environ["show_log"] = old


def verify_fp8_dump_has_channel_quant():
    """Verify PPU_LIB_SHOW_PARAMS=1 emits quant_type:channel on the FP8 Resident-A path."""
    code = (
        "import torch, deep_gemm\n"
        "dev = torch.device('cuda:0')\n"
        "e, n, k = 128, 512, 384\n"
        "rows = [128] * e\n"
        "m = sum(rows)\n"
        "a = torch.zeros((m, k), device=dev, dtype=torch.float8_e4m3fn)\n"
        "b = torch.zeros((e, n, k), device=dev, dtype=torch.float8_e4m3fn)\n"
        "sa = torch.ones((m, 1), device=dev, dtype=torch.float32)\n"
        "sb = torch.ones((e, n, 1), device=dev, dtype=torch.float32)\n"
        "m_rows = torch.tensor(rows, dtype=torch.int32, device=dev)\n"
        "m_idx = torch.repeat_interleave(torch.arange(e, dtype=torch.int32, device=dev), m_rows)\n"
        "out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)\n"
        "deep_gemm.m_grouped_fp8_gemm_nt_nopad((a, sa), (b, sb), out, m_idx, m_rows=m_rows)\n"
        "torch.cuda.synchronize()\n"
    )
    env = os.environ.copy()
    env["PPU_LIB_SHOW_PARAMS"] = "1"
    env["show_log"] = "1"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    combined = proc.stdout + proc.stderr
    assert "[GroupedNoPad_PPU15_ResidentA:]" in combined, f"Resident-A not hit:\n{combined}"
    assert "quant_type:channel" in combined, f"Missing quant_type:channel in dump:\n{combined}"


def run_regression(check_accuracy: bool = True) -> None:
    device = torch.device("cuda:0")

    # 1. FP8 & INT8 Resident-A: 1-phase (K=384) and 3-phase (K=512), full-wave, tail-wave,
    #    non-BM-aligned (+1) tail rows, and skew1 (1 active + 127 empty experts).
    cases = [
        ("fp8_1ph_full_tail", torch.float8_e4m3fn, [128] * 128, 768, 384),
        ("fp8_3ph_tail_rows", torch.float8_e4m3fn, [129] * 128, 512, 512),
        ("fp8_skew1_empty",   torch.float8_e4m3fn, [4097] + [0] * 127, 512, 384),
        ("int8_1ph_full",     torch.int8,          [128] * 128, 768, 384),
        ("int8_3ph_tail",     torch.int8,          [129] * 128, 512, 512),
    ]
    for idx, (tag, dtype, rows, n, k) in enumerate(cases, 1):
        a, sa, b, sb, m_idx, m_rows = make_inputs(rows, n, k, dtype, 7100 + idx, device)
        m = sum(rows)
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
        log = run_with_log(lambda: invoke_nopad(dtype, a, sa, b, sb, out, m_idx, m_rows=m_rows))
        assert "[GroupedNoPad_PPU15_ResidentA:]" in log, f"{tag}: expected Resident-A path:\n{log}"
        assert "stack:0" in log, f"{tag}: unexpected register spill:\n{log}"
        if check_accuracy:
            assert not torch.isnan(out).any().item() and not torch.isinf(out).any().item(), f"{tag}: NaN/Inf"
            ref = ref_nopad_fp32(a, sa, b, sb, m_rows)
            cd = calc_cos_diff(out, ref)
            assert cd < 1e-3, f"{tag}: cos_diff={cd:.3e} >= 1e-3"
            print(f"[PASS] {tag}: cos_diff={cd:.3e}")

    # 2. Unaligned BF16 output view (data_ptr % 4 == 2) on BOTH full-row (128) and tail-row (129)
    #    with out-of-view guard sentinels.
    sentinel = torch.tensor(-7.25, dtype=torch.bfloat16, device=device)
    for tag, rows in (("full_row_unaligned", [128] * 128), ("tail_row_unaligned", [129] * 128)):
        n, k = 512, 384
        a, sa, b, sb, m_idx, m_rows = make_inputs(rows, n, k, torch.float8_e4m3fn, 7200 + rows[0], device)
        m = sum(rows)
        out_aligned = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
        invoke_nopad(torch.float8_e4m3fn, a, sa, b, sb, out_aligned, m_idx, m_rows=m_rows)

        backing = torch.full((m * n + 2,), sentinel.item(), dtype=torch.bfloat16, device=device)
        out_unaligned = backing[1:1 + m * n].view(m, n)
        assert out_unaligned.is_contiguous()
        assert out_unaligned.data_ptr() % 4 == 2, "expected 2-byte-only aligned BF16 view"
        log = run_with_log(lambda: invoke_nopad(torch.float8_e4m3fn, a, sa, b, sb, out_unaligned, m_idx, m_rows=m_rows))
        assert "[GroupedNoPad_PPU15_ResidentA:]" in log, f"{tag}: expected Resident-A path:\n{log}"
        if check_accuracy:
            assert torch.equal(out_unaligned, out_aligned), f"{tag}: unaligned view differs from aligned output"
            assert torch.equal(backing[0], sentinel), f"{tag}: pre-view guard overwritten"
            assert torch.equal(backing[-1], sentinel), f"{tag}: post-view guard overwritten"
            print(f"[PASS] {tag}: bit-exact match & guards intact")

    # 3. m_rows=None (at::bincount path) hits Resident-A and matches FP32 ref.
    a, sa, b, sb, m_idx, m_rows = make_inputs([128] * 128, 512, 384, torch.float8_e4m3fn, 7301, device)
    m = 128 * 128
    out_none = torch.full((m, 512), float("nan"), dtype=torch.bfloat16, device=device)
    log = run_with_log(lambda: invoke_nopad(torch.float8_e4m3fn, a, sa, b, sb, out_none, m_idx, m_rows=None))
    assert "[GroupedNoPad_PPU15_ResidentA:]" in log, f"m_rows=None did not hit Resident-A:\n{log}"
    if check_accuracy:
        cd = calc_cos_diff(out_none, ref_nopad_fp32(a, sa, b, sb, m_rows))
        assert cd < 1e-3, f"m_rows=None cos_diff={cd:.3e}"
        print(f"[PASS] m_rows=None: cos_diff={cd:.3e}")

    # 4. Explicit configs priority fallback: must NOT be hijacked by Resident-A.
    num_sms = deep_gemm.get_num_sms()
    explicit_cfg = (num_sms, 128, 128, 128, 64, 64, 3, (98304, 128, 0))
    out_exp = torch.full((m, 512), float("nan"), dtype=torch.bfloat16, device=device)
    log = run_with_log(
        lambda: invoke_nopad(torch.float8_e4m3fn, a, sa, b, sb, out_exp, m_idx, m_rows=m_rows, configs=explicit_cfg)
    )
    assert "[GroupedNoPad:]" in log and "[GroupedNoPad_PPU15_ResidentA:]" not in log, (
        f"explicit configs must fall back to legacy path:\n{log}"
    )
    if check_accuracy:
        cd = calc_cos_diff(out_exp, ref_nopad_fp32(a, sa, b, sb, m_rows))
        assert cd < 1e-3, f"explicit configs cos_diff={cd:.3e}"
        print(f"[PASS] explicit_configs_fallback: cos_diff={cd:.3e}")

    # 5. Low-E (< 128) fallback stays on legacy path.
    a_lo, sa_lo, b_lo, sb_lo, m_idx_lo, m_rows_lo = make_inputs([128] * 32, 512, 384, torch.float8_e4m3fn, 7302, device)
    out_lo = torch.full((32 * 128, 512), float("nan"), dtype=torch.bfloat16, device=device)
    log = run_with_log(lambda: invoke_nopad(torch.float8_e4m3fn, a_lo, sa_lo, b_lo, sb_lo, out_lo, m_idx_lo, m_rows=m_rows_lo))
    assert "[GroupedNoPad:]" in log and "[GroupedNoPad_PPU15_ResidentA:]" not in log, (
        f"E=32 must fall back to legacy path:\n{log}"
    )
    print("[PASS] low_e_fallback")

    # 6. FP8 PPU_LIB_SHOW_PARAMS=1 emits quant_type:channel metadata.
    verify_fp8_dump_has_channel_quant()
    print("[PASS] fp8_show_params_quant_type_channel")


if __name__ == "__main__":
    run_regression(check_accuracy=True)
