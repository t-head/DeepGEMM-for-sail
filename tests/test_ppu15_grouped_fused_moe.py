"""Regression checks for PPU0015 A8W8 per-channel MGroupedFused fast path and Pareto N-tile refinement."""
import contextlib
import os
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


def run_with_log(fn) -> str:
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


def calc_cos_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x64 = x.double()
    y64 = y.double()
    denom = (x64 * x64 + y64 * y64).sum().item()
    return 1.0 - (2.0 * (x64 * y64).sum().item()) / denom if denom > 0.0 else 0.0


def ref_fused_fp32(a, sa, b, sb, m_rows, expert_ids_and_cumsum, sorted_token_ids, aligned_num_m_blocks, block_m):
    n = b.size(1)
    m_sum = int(m_rows.sum().item())
    ref = torch.zeros((m_sum, n), dtype=torch.float32, device=a.device)
    nb = int(aligned_num_m_blocks.item())
    meta = expert_ids_and_cumsum[:nb].cpu().tolist()
    sids = sorted_token_ids[:nb]
    for bi in range(nb):
        eid, group_m, first_blk, group_row_off = meta[bi]
        blk_in_group = bi - first_blk
        row_off = group_row_off + blk_in_group * block_m
        valid_m = min(block_m, group_m - blk_in_group * block_m)
        if valid_m <= 0:
            continue
        toks = sids[bi, :valid_m].long()
        ai = a[toks].float()
        sai = sa[toks]
        bi_w = b[eid].float()
        sbi = sb[eid].t()
        ref[row_off:row_off + valid_m] = (ai @ bi_w.t()) * sai * sbi
    return ref


def make_inputs(num_tokens, topk, n, k, e, routing, dtype, seed, device):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    if dtype == torch.float8_e4m3fn:
        a = (torch.randn((num_tokens, k), device=device, generator=g) * 0.5).to(torch.float8_e4m3fn)
        b = (torch.randn((e, n, k), device=device, generator=g) * 0.5).to(torch.float8_e4m3fn)
        sa = torch.rand((num_tokens, 1), device=device, generator=g) * 0.1 + 0.05
        sb = torch.rand((e, n, 1), device=device, generator=g) * 0.1 + 0.05
    else:
        a = torch.randint(-64, 65, (num_tokens, k), device=device, generator=g, dtype=torch.int8)
        b = torch.randint(-64, 65, (e, n, k), device=device, generator=g, dtype=torch.int8)
        sa = torch.rand((num_tokens, 1), device=device, generator=g) * 0.02 + 0.01
        sb = torch.rand((e, n, 1), device=device, generator=g) * 0.02 + 0.01
    if routing == "balanced":
        scores = torch.rand((num_tokens, e), device=device, generator=g)
        topk_ids = torch.topk(scores, topk, dim=-1).indices.to(torch.int32)
    elif routing == "skew1":
        topk_ids = torch.zeros((num_tokens, topk), dtype=torch.int32, device=device)
    elif routing == "edge_plus1":
        total = num_tokens * topk
        topk_ids = (torch.arange(total, device=device, dtype=torch.int32) % e).view(num_tokens, topk)
    else:
        raise ValueError(routing)
    return a, sa, b, sb, topk_ids


def invoke_fused(dtype, a, sa, b, sb, out, m_rows, meta, sids, nb, cfg):
    fn = (
        deep_gemm.m_grouped_fp8_gemm_nt_fused
        if dtype == torch.float8_e4m3fn
        else deep_gemm.m_grouped_int8_gemm_nt_fused
    )
    fn((a, sa), (b, sb), out, m_rows, meta, sids, nb, cfg)
    torch.cuda.synchronize()


def run_regression(check_accuracy: bool = True) -> None:
    device = torch.device("cuda:0")

    # 1. PPU15Fast FP8 & INT8: Pareto BN=192, standard BN=256, odd N=381, skew1 (127 empty),
    #    and edge_plus1 (every expert gets 257 rows -> valid_m=1 tail block).
    fast_cases = [
        ("fp8_pareto_N384",  torch.float8_e4m3fn, 4096, 8, 384, 512, 128, "balanced",   192),
        ("fp8_odd_N381",     torch.float8_e4m3fn, 4096, 8, 381, 512, 128, "balanced",   192),
        ("fp8_std_N768",     torch.float8_e4m3fn, 4096, 8, 768, 512, 128, "balanced",   256),
        ("fp8_skew1_N384",   torch.float8_e4m3fn, 4096, 8, 384, 512, 128, "skew1",      192),
        ("fp8_tail1_N384",   torch.float8_e4m3fn, 4112, 8, 384, 512, 128, "edge_plus1", 192),
        ("int8_pareto_N384", torch.int8,          4096, 8, 384, 512, 128, "balanced",   192),
        ("int8_odd_N381",    torch.int8,          4096, 8, 381, 512, 128, "balanced",   192),
        ("int8_std_N768",    torch.int8,          4096, 8, 768, 512, 128, "balanced",   256),
    ]
    for idx, (tag, dtype, num_tok, topk, n, k, e, routing, exp_bn) in enumerate(fast_cases, 1):
        a, sa, b, sb, topk_ids = make_inputs(num_tok, topk, n, k, e, routing, dtype, 8100 + idx, device)
        cfg, m_rows, meta, sids, nb, _, _ = deep_gemm.moe_align_block_size(a, b, topk_ids, perchannel_quant=True)
        assert cfg[2] == exp_bn, f"{tag}: expected BN={exp_bn}, got cfg={cfg}"
        out = torch.full((num_tok * topk, n), float("nan"), dtype=torch.bfloat16, device=device)
        log = run_with_log(lambda: invoke_fused(dtype, a, sa, b, sb, out, m_rows, meta, sids, nb, cfg))
        assert "PPU15Fast:]" in log, f"{tag}: expected PPU15Fast:\n{log}"
        assert "stack:0" in log, f"{tag}: unexpected spill:\n{log}"
        if check_accuracy:
            assert not torch.isnan(out).any().item() and not torch.isinf(out).any().item(), f"{tag}: NaN/Inf"
            ref = ref_fused_fp32(a, sa, b, sb, m_rows, meta, sids, nb, cfg[1])
            cd = calc_cos_diff(out, ref)
            assert cd < 1e-3, f"{tag}: cos_diff={cd:.3e} >= 1e-3"
            print(f"[PASS] {tag}: BN={cfg[2]} cos_diff={cd:.3e}")

    # 2. Refined-to-legacy branch (N=64, K=1024): Pareto refines BN=128->64 while keeping occ=4 legacy engine.
    a64, sa64, b64, sb64, topk64 = make_inputs(4096, 8, 64, 1024, 128, "balanced", torch.float8_e4m3fn, 8201, device)
    cfg64, m_rows64, meta64, sids64, nb64, _, _ = deep_gemm.moe_align_block_size(a64, b64, topk64, perchannel_quant=True)
    assert cfg64[2] == 64, f"refined_legacy_N64: expected BN=64, got cfg={cfg64}"
    out64 = torch.full((4096 * 8, 64), float("nan"), dtype=torch.bfloat16, device=device)
    log64 = run_with_log(
        lambda: invoke_fused(torch.float8_e4m3fn, a64, sa64, b64, sb64, out64, m_rows64, meta64, sids64, nb64, cfg64)
    )
    assert "[C++ JIT FusedMoeGemm-Perchannel-fp8:]" in log64 and "PPU15Fast:]" not in log64, (
        f"refined_legacy_N64 should run legacy engine:\n{log64}"
    )
    if check_accuracy:
        cd64 = calc_cos_diff(out64, ref_fused_fp32(a64, sa64, b64, sb64, m_rows64, meta64, sids64, nb64, cfg64[1]))
        assert cd64 < 1e-3, f"refined_legacy_N64 cos_diff={cd64:.3e}"
        print(f"[PASS] refined_legacy_N64: BN={cfg64[2]} cos_diff={cd64:.3e}")

    # 3. Explicit config preservation: moe_align_block_size must NOT override caller's explicit config.
    a_e, sa_e, b_e, sb_e, topk_e = make_inputs(4096, 8, 384, 512, 128, "balanced", torch.float8_e4m3fn, 8202, device)
    auto_cfg, *_ = deep_gemm.moe_align_block_size(a_e, b_e, topk_e, perchannel_quant=True)
    exp_cfg = (auto_cfg[0], auto_cfg[1], 256, auto_cfg[3], auto_cfg[4], 64, auto_cfg[6])
    kept_cfg, m_rows_e, meta_e, sids_e, nb_e, _, _ = deep_gemm.moe_align_block_size(
        a_e, b_e, topk_e, config=exp_cfg, perchannel_quant=True
    )
    assert auto_cfg[2] == 192 and tuple(kept_cfg) == tuple(exp_cfg), f"explicit config overridden: {kept_cfg}"
    print(f"[PASS] explicit_config_preserved: auto_bn={auto_cfg[2]} kept_bn={kept_cfg[2]}")

    # 4. Incomplete A-copy M-tiling guard: explicit (BM=192, BN=256, BK=64, WM=48, WN=64, stages=8) has
    #    TILER_M=128 which does not divide BM=192; must be rejected by PPU15Fast and fall back safely.
    num_sms = deep_gemm.get_num_sms()
    bad_m_tiling_cfg = (num_sms, 192, 256, 64, 48, 64, 8)
    cfg_b, m_rows_b, meta_b, sids_b, nb_b, _, _ = deep_gemm.moe_align_block_size(
        a_e, b_e, topk_e, config=bad_m_tiling_cfg, perchannel_quant=True
    )
    out_b = torch.full((4096 * 8, 384), float("nan"), dtype=torch.bfloat16, device=device)
    log_b = run_with_log(
        lambda: invoke_fused(torch.float8_e4m3fn, a_e, sa_e, b_e, sb_e, out_b, m_rows_b, meta_b, sids_b, nb_b, cfg_b)
    )
    assert "[C++ JIT FusedMoeGemm-Perchannel-fp8:]" in log_b and "PPU15Fast:]" not in log_b, (
        f"incomplete M-copy tiling (BM=192, BK=64) must fall back to legacy path:\n{log_b}"
    )
    if check_accuracy:
        cd_b = calc_cos_diff(out_b, ref_fused_fp32(a_e, sa_e, b_e, sb_e, m_rows_b, meta_b, sids_b, nb_b, cfg_b[1]))
        assert cd_b < 1e-3, f"incomplete_m_tiling_fallback cos_diff={cd_b:.3e}"
        print(f"[PASS] incomplete_m_tiling_fallback (BM=192, BK=64): cos_diff={cd_b:.3e}")

    # 5. Unaligned BF16 output view (data_ptr % 4 == 2) with untouched pre/post guard sentinels.
    sentinel = torch.tensor(-6.5, dtype=torch.bfloat16, device=device)
    a_u, sa_u, b_u, sb_u, topk_u = make_inputs(4112, 8, 384, 512, 128, "edge_plus1", torch.float8_e4m3fn, 8203, device)
    cfg_u, m_rows_u, meta_u, sids_u, nb_u, _, _ = deep_gemm.moe_align_block_size(a_u, b_u, topk_u, perchannel_quant=True)
    m_sum_u = 4112 * 8
    out_al = torch.full((m_sum_u, 384), float("nan"), dtype=torch.bfloat16, device=device)
    invoke_fused(torch.float8_e4m3fn, a_u, sa_u, b_u, sb_u, out_al, m_rows_u, meta_u, sids_u, nb_u, cfg_u)

    backing = torch.full((m_sum_u * 384 + 2,), sentinel.item(), dtype=torch.bfloat16, device=device)
    out_un = backing[1:1 + m_sum_u * 384].view(m_sum_u, 384)
    assert out_un.is_contiguous() and out_un.data_ptr() % 4 == 2
    log_u = run_with_log(
        lambda: invoke_fused(torch.float8_e4m3fn, a_u, sa_u, b_u, sb_u, out_un, m_rows_u, meta_u, sids_u, nb_u, cfg_u)
    )
    assert "PPU15Fast:]" in log_u, f"unaligned_view expected PPU15Fast:\n{log_u}"
    if check_accuracy:
        assert torch.equal(out_un, out_al), "unaligned view differs from aligned output"
        assert torch.equal(backing[0], sentinel), "pre-view guard overwritten"
        assert torch.equal(backing[-1], sentinel), "post-view guard overwritten"
        print("[PASS] unaligned_bf16_view: bit-exact match & guards intact")


if __name__ == "__main__":
    run_regression(check_accuracy=True)
