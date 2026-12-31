import torch
import torch.nn.functional as F
import time
from typing import Tuple
import deep_gemm
from deep_gemm import preprocess_weights_and_scales, PreprocessMode, moe_align_block_size
from deep_gemm.utils.math import ceil_div
from deep_gemm.testing.numeric import calc_diff
from utils import construct, check_signal, construct_group_m_list, get_ref_backend, find_next_power_of_2, silu_and_mul_post_quant_torch
from utils import construct_contiguous_grouped as construct_nopad_base
from utils import construct_grouped_masked as construct_masked_base
import argparse

# torch.cuda.manual_seed(42)

def right_shift_unsigned(x, shift):
    return (x >> shift) & ((1 << (32 - shift)) - 1)

def quantize_fp4_torch(src_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    assert src_tensor.dtype in {torch.float32, torch.bfloat16, torch.float16}
    device = src_tensor.device
    *batch_dims, N, K = src_tensor.shape
    assert K % 2 == 0

    src = src_tensor.to(torch.float32)
    padded_K = ((K + 31) // 32) * 32
    pad_amount = padded_K - K
    padded_src = F.pad(src, (0, pad_amount))
    valid_mask = F.pad(torch.ones_like(src, dtype=torch.bool), (0, pad_amount))

    abs_src = torch.abs(padded_src)
    abs_src = torch.where(valid_mask, abs_src, torch.tensor(-1.0, device=device))
    abs_groups = abs_src.view(*batch_dims, N, padded_K // 32, 32)
    max_val, _ = abs_groups.max(dim=-1, keepdim=True)

    dequant_scale = max_val / 6.0
    ds_int = dequant_scale.view(torch.int32)
    ds_int_rounded = (ds_int + 0x007FFFFF) & 0x7F800000
    dequant_scale_rounded = ds_int_rounded.view(torch.float32)
    quant_scale = torch.where(dequant_scale_rounded == 0, torch.tensor(0.0, device=device), 1.0 / dequant_scale_rounded)

    padded_src_groups = padded_src.view(*batch_dims, N, padded_K // 32, 32)
    quant_tensor = padded_src_groups * quant_scale
    quant_tensor = quant_tensor.view(*batch_dims, N, padded_K)[..., :K]

    q_int = quant_tensor.contiguous().view(torch.int32)
    signs = q_int & 0x80000000
    exponents = right_shift_unsigned(q_int, 23) & 0xFF
    mantissas = q_int & 0x7FFFFF

    E8_BIAS, E2_BIAS = 127, 1
    mantissas = torch.where(exponents < E8_BIAS, (0x400000 | right_shift_unsigned(mantissas, 1)) >> (E8_BIAS - exponents - 1), mantissas)
    exponents = torch.maximum(exponents, torch.tensor(E8_BIAS - E2_BIAS, device=device)) - (E8_BIAS - E2_BIAS)

    e2m1_tmp = right_shift_unsigned(((exponents << 2) | right_shift_unsigned(mantissas, 21)) + 1, 1)
    e2m1_tmp = torch.minimum(e2m1_tmp, torch.tensor(0x7, device=device))
    e2m1_value = (right_shift_unsigned(signs, 28) | e2m1_tmp).to(torch.uint8)

    e2m1_value = e2m1_value.view(*batch_dims, N, K // 2, 2)
    packed_tensor = e2m1_value[..., 0] | (e2m1_value[..., 1] << 4)
    scale_uint8 = (ds_int_rounded.squeeze(-1) >> 23).to(torch.uint8)

    return packed_tensor, scale_uint8

def dequantize_fp4_torch(quant_tensor: torch.Tensor, scale: torch.Tensor, target_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    assert quant_tensor.dtype == torch.uint8 and scale.dtype == torch.uint8
    assert target_dtype in {torch.float32, torch.bfloat16, torch.float16}

    device = quant_tensor.device
    *batch_dims, N, packed_K = quant_tensor.shape
    K = packed_K * 2

    quant_int = quant_tensor.to(torch.int32)
    evens = quant_int & 0xF
    odds = (quant_int >> 4) & 0xF

    vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    lookup_table = torch.tensor(vals + [-v for v in vals], dtype=torch.float32, device=device)
    fp32_tensor = torch.stack([lookup_table[evens], lookup_table[odds]], dim=-1).view(*batch_dims, N, K)

    dq_scale = (scale.to(torch.int32) << 23).view(torch.float32)
    padded_K = dq_scale.shape[-1] * 32
    padded_tensor = F.pad(fp32_tensor, (0, padded_K - K))
    padded_tensor = padded_tensor.view(*batch_dims, N, dq_scale.shape[-1], 32)
    out_padded = (padded_tensor * dq_scale.unsqueeze(-1)).view(*batch_dims, N, padded_K)

    return out_padded[..., :K].to(target_dtype)

def test_gemm(args):
    m, n, k = args['m'], args['n'], args['k']
    x, y, out, ref_out = construct(m, k, n, torch.uint8)
    bias = torch.randn(1, n, dtype=torch.float32, device='cuda') if args.get("with_bias", True) else None

    deep_gemm.gemm_fp4_fp4_bf16_nt(x, y, bias, out)

    ref_out = (ref_out.float() + bias).to(torch.bfloat16) if bias is not None else ref_out
    # import ipdb; ipdb.set_trace()
    diff = calc_diff(out, ref_out)
    if diff >= 0.001:
        print("ref_out:", ref_out)
        print("out:", out)
        torch.testing.assert_close(out, ref_out, rtol=1e-3, atol=1e-4)
    assert diff < 0.001, f'{m=}, {k=}, {n=}, {diff:.5f}'
    print(f"Passed with acc_check. diff: {diff}\n")


def test_mxfp4_preprocessing(check_accuracy=True):
    for device in ('cpu', 'cuda'):
        for prefix in ((5,), (2, 5)):
            for groups in (1, 3, 4):
                shape = (*prefix, groups * 2)
                count = 1
                for extent in shape:
                    count *= extent
                raw = (torch.arange(count, device=device) % 27 + 114).byte().reshape(shape)[..., ::2]
                # Explicit byte packing in a separate reference, including zero padding.
                host = raw.cpu().int()
                if groups % 2:
                    host = F.pad(host, (0, 1))
                expected = (host[..., ::2] | (host[..., 1::2] << 8)).to(torch.uint16)
                expected = expected.transpose(-1, -2).contiguous().transpose(-1, -2)
                weight = torch.zeros((*prefix, groups * 16), device=device, dtype=torch.uint8)
                for scale in (raw, expected.to(device)):
                    prepared, actual = preprocess_weights_and_scales(PreprocessMode.MXFP4, False, weight, scale)
                    assert prepared.data_ptr() == weight.data_ptr()
                    absent, scale_only = preprocess_weights_and_scales(PreprocessMode.MXFP4, False, None, scale)
                    assert absent is None
                    default, omitted = preprocess_weights_and_scales(PreprocessMode.MXFP4, False, weight_scale=scale)
                    assert default is None
                    for result in (actual, scale_only, omitted, deep_gemm.preprocess_mxfp4_scales(scale=scale)):
                        assert result.dtype == expected.dtype and result.shape == expected.shape
                        if check_accuracy:
                            assert result.stride() == expected.stride() and torch.equal(result.cpu(), expected)
        try:
            preprocess_weights_and_scales(PreprocessMode.MXFP4, False)
        except RuntimeError:
            pass
        else:
            raise AssertionError('accepted missing MXFP4 scales')
        print(f'PASS unified MXFP4 weights, scale-only, defaults and legacy alias: {device}')


def test_m_grouped_gemm_nopad(args) -> None:
    num_groups, m, n, k, distribution = args['groups'], args['m'], args['n'], args['k'], args['distribution']
    with_bias = args.get("with_bias", True)
    m, x, y, m_indices, out, ref_out = construct_nopad_base(num_groups, m, k, n, torch.uint8, distribution, 1)
    bias = torch.randn((num_groups, n), device='cuda', dtype=torch.float) if with_bias else None
    if bias is not None:
        ref_out = (ref_out.float() + torch.where((m_indices != -1).unsqueeze(1), bias[m_indices.clamp(min=0)], torch.zeros_like(bias[0]))).to(torch.bfloat16)

    deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_nopad(x, y, bias, out, m_indices)

    diff = calc_diff(out, ref_out)
    if diff >= 0.001:
        print("ref_out:", ref_out)
        print("out:", out)
        torch.testing.assert_close(out, ref_out, rtol=1e-3, atol=1e-4)
    assert diff < 0.001, f'{m=}, {k=}, {n=}, {diff:.5f}'
    print(f"Passed with acc_check. diff: {diff}\n")
    return

def _check_grouped_fused_bounds(reject, trace=None, *, check_accuracy=True):
    """Exercise both packed K tails, compact destinations and empty scale tensors."""
    cfg = (deep_gemm.get_num_sms(), 16, 64, 128, 16, 32, 3)

    def full(shape, value, dtype=torch.uint8):
        return torch.full(shape, value, dtype=dtype, device='cuda')

    def inputs(p):
        pairs = (p + 31) // 32
        return ((full((1, p), 0x22), full((1, pairs), 0x7f7f, torch.uint16)),
                (full((3, 128, p), 0x22), full((3, pairs, 128), 0x7f7f, torch.uint16).transpose(1, 2)))

    def align(topk, tile=cfg):
        return moe_align_block_size(a[0], b[0], full((1, topk), 2, torch.int32), config=tile)

    def call(out, scales):
        deep_gemm.m_grouped_fp4_gemm_nt_fused(a, b, out, rows, meta, order, blocks, cfg, out_scale=scales)

    a, b = inputs(64)
    empty = full((0, 7), 0, torch.uint16)
    if check_accuracy:
        for bk, wn in ((128, 64), (384, 32)):
            reject('invalid GroupedFused FP4 tile', lambda: align(1, (cfg[0], 16, 64, bk, 16, wn, 3)))
        _, rows, meta, order, blocks, _, _ = align(3)
        packed, scales = full((3, 32), 0), full((3, 1), 0, torch.uint16)
        reject('output capacity', lambda: call(full((2, 128), 0, torch.bfloat16), empty))
        reject('output capacity', lambda: call(packed[:2], scales[:2]))
        reject('out_scale shape', lambda: call(packed, scales[:2]))

    for p in (400, 64):  # Pipeline refill and a tightly allocated single tile.
        a, b = inputs(p)
        _, rows, meta, order, blocks, _, _ = align(1)
        out = full((1, 128), float('nan'), torch.bfloat16)
        if trace:
            trace('ThreadblockShape[16, 64, 128], WarpShape[16, 32, 128]', lambda: call(out, empty))
        else:
            call(out, empty)
        if not check_accuracy:
            continue
        assert a[0].untyped_storage().nbytes() == p
        lhs = dequantize_fp4_torch(a[0], a[1].view(torch.uint8), torch.float32)
        rhs = dequantize_fp4_torch(b[0][2], b[1][2].contiguous().view(torch.uint8), torch.float32)
        ref = lhs @ rhs.T
        diff = float(calc_diff(out, ref))
        assert abs(diff) < 0.001 and torch.equal(out.float(), ref) and empty.shape == (0, 7)
        print('exact FP32 tail', p * 2, diff)
    out.fill_(float('nan'))
    deep_gemm.m_grouped_fp4_gemm_nt_nopad(a, b, None, out, full((1,), 2, torch.int32), rows, out_scale=empty)
    if check_accuracy:
        assert torch.equal(out.float(), ref) and empty.shape == (0, 7)
        print('empty out_scale passed NoPad GroupedFused')

    # Shift the compact row start and check all guard rows in the underlying storage.
    _, rows, meta, order, blocks, _, _ = align(3)
    for fused in (False, True):
        buf = full((6, 32 if fused else 128), 0, torch.uint8 if fused else torch.bfloat16)
        scales = full((6, 1), 0, torch.uint16)
        if not check_accuracy:
            call(buf[:3], scales[:3] if fused else empty)
            continue
        for start in (0, 2, 3):
            buf.zero_()
            scales.zero_()
            meta[0, 3] = start
            call(buf[:3], scales[:3] if fused else empty)
            idx = torch.arange(6, device='cuda')
            valid = (idx >= start) & (idx < 3)
            assert torch.equal(buf.ne(0).all(1), valid) and not buf[~valid].any()
            if fused:
                assert torch.equal(scales.view(torch.int16).ne(0).flatten(), valid)
        print('guard passed', 'D+SFD' if fused else 'BF16')


def _check_grouped_fused_storage(tile, trace, *, check_accuracy=True):
    """Compare packed D and paired E8M0 scales for a full tile and its final row."""
    cfg = (deep_gemm.get_num_sms(), *tile)
    m, n, k = 129, 256, 256
    x = torch.full((m, k // 2), 0x22, dtype=torch.uint8, device='cuda')
    sx = torch.full((m, k // 64), 0x7f7f, dtype=torch.uint16, device='cuda')
    w = torch.full((1, n, k // 2), 0x22, dtype=torch.uint8, device='cuda')
    sw = torch.full((1, n, k // 32), 127, dtype=torch.uint8, device='cuda')
    # Exact dot products. Vary sign and exponent across the four up-projection groups.
    for j in range(4):
        cols = slice(n // 2 + 32 * j, n // 2 + 32 * (j + 1))
        sw[:, cols] = 121 - j
        if j % 2:
            w[:, cols] = 0xaa
    x[-1].fill_(0x11)
    weights = preprocess_weights_and_scales(PreprocessMode.MXFP4, True, w, sw)
    ids = torch.zeros((m, 1), device='cuda', dtype=torch.int32)
    selected, rows, meta, order, blocks, inv, _ = moe_align_block_size(
        x, w, ids, config=cfg, enable_act_and_quant_fusing=True)
    out = torch.zeros((m, n // 4), device='cuda', dtype=torch.uint8)
    scales = torch.zeros((m, n // 128), device='cuda', dtype=torch.uint16)
    trace('smem_size:70976,', lambda: deep_gemm.m_grouped_fp4_gemm_nt_fused(
        (x, sx), weights, out, rows, meta, order, blocks, cfg, out_scale=scales, swiglu_limit=8.))
    if not check_accuracy:
        return
    assert tuple(selected) == cfg
    lhs = dequantize_fp4_torch(x, sx.view(torch.uint8), torch.float32)
    rhs = dequantize_fp4_torch(w[0], sw[0], torch.float32)
    ref, sf = silu_and_mul_post_quant_torch(lhs @ rhs.T, swiglu_limit=8.)
    assert torch.equal(out.index_select(0, inv.long()), ref)
    actual = scales.view(torch.int16).index_select(0, inv.long()).contiguous().view(torch.uint8)
    assert torch.equal(actual, sf)
    print('GroupedFused 70976 packed D and SFD exact')


def _fp4_fallback_inputs(tokens, topk, groups, *, reference=True):
    """Reference in original route order, independent of the device's expert-local scatter order."""
    rng = torch.Generator(device='cpu').manual_seed(42)

    def packed(shape):
        return torch.randint(256, shape, dtype=torch.uint8, device='cpu', generator=rng).cuda()

    a = packed((tokens, 64)), torch.full((tokens, 2), 0x7f7f, device='cuda', dtype=torch.uint16)
    b = packed((groups, 128, 64)), torch.full((groups, 2, 128), 0x7f7f, device='cuda', dtype=torch.uint16).transpose(1, 2)
    ids = torch.arange(tokens * topk, device='cuda', dtype=torch.int32).view(tokens, topk) % groups
    return a, b, ids, _fp4_route_reference(a, b, ids) if reference else None


def _fp4_route_reference(a, b, ids, valid=None):
    lhs = dequantize_fp4_torch(a[0], a[1].view(torch.uint8), torch.float32)
    rhs = dequantize_fp4_torch(b[0], b[1].contiguous().view(torch.uint8), torch.float32)
    products = (lhs @ rhs.flatten(0, 1).T).view(len(lhs), len(rhs), -1)
    tokens = torch.arange(len(lhs), device='cuda')[:, None].expand_as(ids).flatten()
    experts = ids.flatten().long()
    if valid is not None:
        tokens, experts = tokens[valid], experts[valid]
    return products[tokens, experts]


def _check_route_slots(ids, inv, order, rows, blocks, tokens, topk, bm):
    """Rebuild every padded slot without assuming expert-local scatter order."""
    groups = len(rows)
    assert len(ids) == len(inv) == tokens * topk
    assert len(order) == len(ids) + groups * (bm - 1)
    expected = [tokens] * len(order)
    counts = [0] * groups
    for expert in ids:
        if 0 <= expert < groups:
            counts[expert] += 1
    assert counts == rows
    compact, padded = [0], [0]
    for count in counts:
        compact.append(compact[-1] + count)
        padded.append(padded[-1] + (count + bm - 1) // bm * bm)
    assert blocks * bm == padded[-1]
    for route, (expert, dest) in enumerate(zip(ids, inv)):
        if not 0 <= expert < groups:
            assert dest == -1
            continue
        assert compact[expert] <= dest < compact[expert + 1]
        slot = padded[expert] + dest - compact[expert]
        assert expected[slot] == tokens  # A duplicate destination breaks bijectivity.
        expected[slot] = route // topk
    assert order == expected
    return compact[-1]


def _check_fp4_four_kernel(reject, trace, *, check_accuracy=True):
    tokens, topk, groups = 2049, 8, 9
    a, b, ids, _ = _fp4_fallback_inputs(tokens, topk, groups, reference=False)
    ids.flatten()[[0, 31, 32, 8192, -1]] = torch.tensor(
        [-1, -7, groups, groups + 5, 1024], device='cuda', dtype=ids.dtype)
    cfg = (deep_gemm.get_num_sms(), 16, 64, 128, 16, 32, 3)
    numel = tokens * topk
    _, rows, meta, order, blocks, inv, _ = trace(
        'numel=16392, path=4kernel', lambda: moe_align_block_size(a[0], b[0], ids, config=cfg))
    out = torch.full((numel, 128), float('nan'), device='cuda', dtype=torch.bfloat16)

    def launch(d):
        deep_gemm.m_grouped_fp4_gemm_nt_fused(a, b, d, rows, meta, order, blocks, cfg)

    if check_accuracy:
        assert order.ndim == 1 and inv.ndim == 1 and numel > 16384
        kept = _check_route_slots(ids.flatten().tolist(), inv.tolist(), order.tolist(), rows.tolist(),
                                  blocks.item(), tokens, topk, cfg[1])
        assert kept == numel - 5
        for short in (out[:-1], out[:-tokens]):
            reject('output capacity', lambda: launch(short))
    launch(out)
    if check_accuracy:
        valid = inv >= 0
        ref = _fp4_route_reference(a, b, ids, valid)
        restored = out.index_select(0, inv[valid].long())
        diff = float(calc_diff(restored, ref))
        assert abs(diff) < 0.001 and torch.isnan(out[kept:]).all(), diff
        torch.testing.assert_close(restored.float(), ref, rtol=0.008, atol=0)
        print('fallback FP32', numel, order.numel(), diff)
        print('verified padding, bijection and NaN suffix', kept, numel - kept)


def _check_masked_min_width(trace, *, check_accuracy=True, fused_modes=(False, True)):
    counts = [0, 1, 7, 40]
    mask = torch.tensor(counts, dtype=torch.int32, device='cuda')
    def full(shape, value, dtype=torch.uint8):
        return torch.full(shape, value, dtype=dtype, device='cuda')

    for fused in fused_modes:
        width = 64 if fused else 32
        for n, k in ((512, 256), (width, 512)):  # packed K
            a = full((4, 64, k), 0x22), full((4, k // 32, 64), 0x7f7f, torch.uint16).transpose(1, 2)
            w = full((4, n, k), 0x22)
            raw = full((4, n, k // 16), 127)
            kwargs = {}
            if fused:
                # Gate clamps to 8, up is 4. silu(8)*4 rounds to 4 with scale 2**3.
                raw[:, n // 2:] = 120 if k == 256 else 119
                out = full((4, 64, n // 4), 255)
                sf = full((4, 64, (n + 127) // 128), 0xffff, torch.uint16)
                kwargs = dict(out_scale=sf, swiglu_limit=8.)
            else:
                out = full((4, 64, n), -1232, torch.bfloat16)
            b = preprocess_weights_and_scales(PreprocessMode.MXFP4, fused, w, raw)
            geom = trace('kernel:Static, epilogue:' + ('Fused' if fused else 'NoTsm'),
                         lambda: deep_gemm.m_grouped_fp4_gemm_nt_masked(
                             a, b, None, out, mask, 28, max_block_n=width, **kwargs))
            if check_accuracy:
                assert geom[1] == n // width
                for g, rows in enumerate(counts):
                    assert (out[g, :rows] == (0x66 if fused else 2 * k)).all()
                    assert (out[g, rows:] == (255 if fused else -1232)).all()
                    if fused:
                        scales = sf[g].int()
                        assert (scales[:rows] == (130 if n == 64 else 0x8282)).all()
                        assert (scales[rows:] == 0xffff).all()
                print('verified static minimum', n, k, width)


def _check_grouped_fused_graph(*, check_accuracy=True):
    """Capture routing, GEMM and inverse permutation with fixed tensor addresses."""
    a, b, ids, original = _fp4_fallback_inputs(35, 2, 4, reference=check_accuracy)
    cfg = (deep_gemm.get_num_sms(), 16, 64, 128, 16, 32, 3)
    out = torch.empty((ids.numel(), b[0].size(1)), device='cuda', dtype=torch.bfloat16)

    def routed():
        _, rows, meta, order, blocks, inv, _ = moe_align_block_size(a[0], b[0], ids, config=cfg)
        deep_gemm.m_grouped_fp4_gemm_nt_fused(a, b, out, rows, meta, order, blocks, cfg)
        if check_accuracy:
            return out.index_select(0, inv.long())

    if not check_accuracy:
        routed()
        return
    assert abs(float(calc_diff(routed(), original))) < 0.001
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = routed()
    # Rotate experts, then concentrate all rows on two experts. Both the
    # destination mapping and the number of padded blocks change.
    for i, updated in enumerate(((ids + 1) % 4, ids % 2), 1):
        ids.copy_(updated)
        ref = _fp4_route_reference(a, b, ids)
        assert float(calc_diff(original, ref)) > 0.1
        original = ref
        out.fill_(float('nan'))
        actual.fill_(float('nan'))
        graph.replay()
        diff = float(calc_diff(actual, ref))
        assert abs(diff) < 0.001, diff
        print('GroupedFused graph FP32', i, diff)


def _check_fp4_matrix_scales(cache):
    """Even a layout-compatible singleton can be shorter than the descriptor."""
    def operand(*rows):
        return (torch.full((*rows, 256), 0x22, device='cuda', dtype=torch.uint8),
                torch.full((*rows[:-1], 8, rows[-1]), 0x7f7f, device='cuda', dtype=torch.uint16).transpose(-1, -2))

    def malformed(scale):
        shape = scale.shape
        yield scale[..., :1].contiguous()
        yield scale[..., :-1]
        yield scale[..., :-1, :]
        yield scale.unsqueeze(0)
        yield torch.empty(shape, dtype=torch.float32, device='cuda')
        yield torch.empty(shape, dtype=torch.uint16, device='cpu')
        if scale.ndim == 3:
            yield scale[:-1]
        for width in (15, 17):
            yield torch.empty((*shape[:-1], width), dtype=torch.uint8, device='cuda')
        raw = torch.empty(scale.numel() * 2 + 1, dtype=torch.uint8, device='cuda')
        yield raw[1:].view(*shape[:-1], 16)

    a = operand(32)
    out = torch.empty((32, 512), device='cuda', dtype=torch.bfloat16)
    ids = torch.zeros(32, device='cuda', dtype=torch.int32)
    for grouped, b in ((False, operand(512)), (True, operand(4, 512))):
        for side, pair in (('A', a), ('B', b)):
            for bad in malformed(pair[1]):
                lhs = (a[0], bad) if side == 'A' else a
                rhs = (b[0], bad) if side == 'B' else b
                try:
                    if grouped:
                        deep_gemm.m_grouped_fp4_gemm_nt_nopad(lhs, rhs, None, out, ids)
                    else:
                        deep_gemm.fp4_gemm_nt(lhs, rhs, None, out)
                except RuntimeError as exc:
                    assert f'invalid FP4 {side} scales' in str(exc), exc
                else:
                    raise AssertionError((grouped, side, bad.shape, bad.dtype, bad.device))
                assert not any(f.is_file() for f in cache.rglob('*'))
    print('Dense NoPad invalid A and B scales rejected before JIT')


def _check_fp4_output_alignment(cache=None, trace=None):
    """Use a fresh HGCC cache. A contiguous view can still start two bytes into storage."""
    if cache is None:
        import os
        from pathlib import Path
        cache = Path(os.environ['DG_JIT_CACHE_DIR'])

    def operand(rows):
        return (torch.full((4, rows, 1536), 0x22, device='cuda', dtype=torch.uint8),
                torch.full((4, 48, rows), 0x7f7f, device='cuda', dtype=torch.uint16).transpose(1, 2))

    a, b = operand(96), operand(512)
    mask = torch.tensor([0, 1, 7, 40], device='cuda', dtype=torch.int32)
    ids = torch.zeros(96, device='cuda', dtype=torch.int32)
    storage = torch.empty(4 * 96 * 512 + 1, dtype=torch.bfloat16, device='cuda')
    unaligned = storage[1:].view(4, 96, 512)
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 4 == 2
    storage = torch.empty(4 * 96 * 512 + 2, dtype=torch.bfloat16, device='cuda')
    aligned = storage[2:].view(4, 96, 512)
    assert aligned.data_ptr() % 8 == 4
    lhs, rhs = tuple(x[0] for x in a), tuple(x[0] for x in b)
    gemm = deep_gemm.m_grouped_fp4_gemm_nt_masked
    for alignment, call in (
        (4, lambda: deep_gemm.fp4_gemm_nt(lhs, rhs, None, unaligned[0])),
        (4, lambda: deep_gemm.m_grouped_fp4_gemm_nt_nopad(lhs, b, None, unaligned[0], ids)),
        (4, lambda: gemm(a, b, None, unaligned, mask, 28)),
        (8, lambda: gemm(a, b, None, aligned, mask, 28, swizzle_b=True)),
    ):
        try:
            call()
        except RuntimeError as exc:
            assert f'{alignment}-byte align' in str(exc), exc
        else:
            raise AssertionError('accepted misaligned BF16 output')
        assert not any(f.is_file() for f in cache.rglob('*'))
    # Reject each divisor before shared-memory estimation, routing or JIT.
    tile = (deep_gemm.get_num_sms(), 32, 64, 128, 32, 32, 3)
    meta = ids[:24].view(6, 4)
    order = torch.zeros(220, device='cuda', dtype=torch.int32)
    plain = lhs[0], lhs[1].contiguous()
    invalid = [(field, value) for field in range(7) for value in (0, -1)]
    for field, value in invalid + [(0, tile[0] + 1), (4, 24), (5, 48), (6, 9)]:
        short = (*tile[:field], value, *tile[field + 1:])
        cfg = (*short, (0, 0, 0))
        for name, call in (
            ('Dense', lambda: deep_gemm.fp4_gemm_nt(lhs, rhs, None, aligned[0], configs=cfg)),
            ('NoPad', lambda: deep_gemm.m_grouped_fp4_gemm_nt_nopad(lhs, b, None, aligned[0], ids, configs=cfg)),
            ('masked', lambda: gemm(a, b, None, aligned, mask, 28, configs=cfg)),
            ('GroupedFused', lambda: moe_align_block_size(lhs[0], b[0], ids[:, None], config=short)),
            ('GroupedFused', lambda: deep_gemm.m_grouped_fp4_gemm_nt_fused(
                plain, b, aligned[0], mask, meta, order, ids[:1], short)),
        ):
            try:
                call()
            except RuntimeError as exc:
                assert f'invalid {name} FP4' in str(exc), (short, exc)
            else:
                raise AssertionError((name, short))
            assert not any(f.is_file() for f in cache.rglob('*'))
    _check_fp4_matrix_scales(cache)
    print('Invalid FP4 configs rejected by Dense NoPad Masked GroupedFused routing and GEMM before JIT')
    print('BF16 alignment rejected dense nopad masked swizzle before JIT, 0 files')
    if trace is None:
        return

    storage = torch.empty(4 * 96 * 513 + 1, dtype=torch.bfloat16, device='cuda')
    odd = storage[1:].view(4, 96, 513)
    assert odd.data_ptr() % 4 == 2
    valid = torch.arange(96, device='cuda')[None, :] < mask[:, None]
    cfg = (deep_gemm.get_num_sms(), 32, 256, 128, 32, 32, 3, (0, 0, 0))
    for path, weight, out, options in (
        ('kernel:Static, epilogue:NoTsm', b, aligned, dict(configs=cfg)),
        ('dynamic_tile_id:LargeK_G2', b, aligned, {}),
        ('kernel:Static, epilogue:WithTsm', operand(513), odd, {}),
    ):
        out.fill_(-1232)
        trace(path, lambda: gemm(a, weight, None, out, mask, 28, **options))
        # Packed 0x22 with unit E8M0 scales gives 3072 unit products.
        assert (out[valid] == 3072).all() and (out[~valid] == -1232).all()
    print('BF16 views passed Static DynamicTile WithTsm')


def _check_mxfp4_backend(*, latch=False, check_accuracy=True):
    """Only the HGRTC rejection probe needs an empty compiler cache."""
    import os
    from pathlib import Path

    a, b, ids, ref = _fp4_fallback_inputs(17, 1, 1, reference=check_accuracy)
    cfg = (deep_gemm.get_num_sms(), 16, 64, 128, 16, 32, 3)
    out = torch.full((17, 128), float('nan'), dtype=torch.bfloat16, device='cuda')
    if os.environ['DG_JIT_USE_HGRTC'] == '0':
        _, rows, meta, order, blocks, inv, _ = moe_align_block_size(a[0], b[0], ids, config=cfg)
        deep_gemm.m_grouped_fp4_gemm_nt_fused(a, b, out, rows, meta, order, blocks, cfg)
        if not check_accuracy:
            return
        diff = float(calc_diff(out.index_select(0, inv.long()), ref))
        assert abs(diff) < 0.001, diff
        print('HGCC FP32', os.environ['DG_JIT_DISABLE_PCH'], diff)
        return

    cache = Path(os.environ['DG_JIT_CACHE_DIR'])
    mask = torch.tensor([17], dtype=torch.int32, device='cuda')
    meta = torch.tensor([[0, 17, 0, 0], [0, 17, 0, 0]], dtype=torch.int32, device='cuda')
    order = torch.arange(32, dtype=torch.int32, device='cuda').clamp_max_(17)
    blocks = torch.tensor([2], dtype=torch.int32, device='cuda')
    batched = a[0][None], a[1].T.contiguous().T[None]
    for call in (
        lambda: deep_gemm.fp4_gemm_nt((a[0], batched[1][0]), (b[0][0], b[1][0]), None, out),
        lambda: deep_gemm.m_grouped_fp4_gemm_nt_masked(batched, b, None, out[None], mask, 17),
        lambda: deep_gemm.m_grouped_fp4_gemm_nt_nopad(a, b, None, out, ids.flatten()),
        lambda: deep_gemm.m_grouped_fp4_gemm_nt_fused(a, b, out, mask, meta, order, blocks, cfg),
        lambda: moe_align_block_size(a[0], b[0], ids, config=cfg),
    ):
        try:
            call()
        except RuntimeError as exc:
            assert 'MXFP4 GEMM requires HGCC. Set DG_JIT_USE_HGRTC=0.' in str(exc), exc
        else:
            raise AssertionError('expected pre-JIT HGRTC rejection')
        assert not any(f.is_file() for f in cache.rglob('*'))
    print('HGRTC rejected dense masked nopad fused align before JIT, 0 files')

    if latch:
        # Reach the compiler through a non-FP4 operator. SDK 2.2.1 may
        # leave an unreadable binary, but the compiler was already selected.
        try:
            moe_align_block_size(out, out[None], ids, config=cfg)
            torch.cuda.synchronize()
        except RuntimeError as exc:
            assert 'Failed to inspect' in str(exc) and 'not recognized as a valid object file' in str(exc), exc
        sources = list(cache.rglob('kernel.cu'))
        assert len(sources) == 1 and 'ppu0010_moe_align_single_block' in sources[0].read_text()
        def snapshot():
            return {p: p.stat().st_mtime_ns for p in cache.rglob('*') if p.is_file()}
        before = snapshot()
        os.environ['DG_JIT_USE_HGRTC'] = '0'
        try:
            deep_gemm.m_grouped_fp4_gemm_nt_masked(batched, b, None, out[None], mask, 17)
        except RuntimeError as exc:
            assert 'MXFP4 GEMM requires HGCC' in str(exc), exc
        else:
            raise AssertionError('accepted a cached HGRTC compiler')
        assert snapshot() == before
        print('Cached HGRTC rejected after 1 -> 0, no new files')


def test_masked_dynamic_tile(check_accuracy=True, *, lut_only=False):
    """Check the actual selected path as the legacy return tuple can alias a static tile."""
    import ctypes
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    def operand(rows):
        data = torch.randint(256, (4, rows, 1536), dtype=torch.uint8, device='cuda')
        scales = torch.randint(125, 128, (4, 48, rows, 2), dtype=torch.uint8, device='cuda')
        return data, scales.view(torch.uint16).squeeze(-1).transpose(1, 2)

    def decode(pair):
        data, scales = pair
        return dequantize_fp4_torch(data, scales.contiguous().view(torch.uint8), torch.float32)

    def check(out, counts):
        lhs, rhs = decode(a), decode(b)
        for g, rows in enumerate(counts):
            assert (out[g, rows:] == sentinel).all(), f'invalid rows overwritten in group {g}'
            if rows:
                ref = lhs[g, :rows] @ rhs[g].T
                assert calc_diff(out[g, :rows], ref) < 0.001, (g, rows)

    def traced(path, fn):
        # Capture C++ printf as well as the returned geometry. Restore stdout even on JIT failure.
        flush = ctypes.CDLL(None).fflush
        with tempfile.TemporaryFile() as log, patch.dict(os.environ, show_log='1'):
            flush(None)
            saved = os.dup(1)
            try:
                os.dup2(log.fileno(), 1)
                result = fn()
            finally:
                flush(None)
                os.dup2(saved, 1)
                os.close(saved)
                log.seek(0)
                trace = log.read().decode(errors='replace')
                print(trace)
        if check_accuracy:
            assert path in trace, trace
        return result

    def run(path, em=28, **options):
        out.fill_(sentinel)
        result = traced(path, lambda: gemm(a, b, None, out, mask, em, **options))
        if check_accuracy:
            check(out, counts)
        return result

    def fused_scales(path, em, **options):
        # 2048 unit products. Clamp the gate to 8 and vary the up projection
        # by 32-column group. Each packed scale slot has two distinct bytes.
        x = torch.zeros_like(a[0])
        x[..., :1024] = 0x22
        w = torch.full_like(b[0], 0x22)
        raw = torch.full((4, 512, 96), 127, device='cuda', dtype=torch.uint8)
        for j in range(8):
            start = 256 + 32 * j
            raw[:, start:start + 32] = 118 - j
            if j % 2:
                w[:, start:start + 32] = 0xaa
        y = preprocess_weights_and_scales(PreprocessMode.MXFP4, True, w, raw)
        packed = torch.full((4, 64, 128), 255, device='cuda', dtype=torch.uint8)
        post = torch.zeros((4, 64, 4), device='cuda', dtype=torch.uint16)
        lhs = (x, torch.full_like(a[1], 0x7f7f))
        traced(path, lambda: gemm(lhs, y, None, packed, mask, em, out_scale=post,
                                  swiglu_limit=8., **options))
        if check_accuracy:
            assert post.stride() == (256, 1, 64)
            scales = post.contiguous().view(torch.uint8)
            # silu(8) * (+/- 4 * 2**-j) rounds to +/-4 with exponent 3-j.
            expected = torch.tensor(list(range(130, 122, -1)), device='cuda', dtype=torch.uint8)
            values = torch.tensor([0x66, 0xee] * 4, device='cuda', dtype=torch.uint8).repeat_interleave(16)
            for g, rows in enumerate(counts):
                assert (scales[g, :rows] == expected).all() and (packed[g, :rows] == values).all()
                assert (scales[g, rows:] == 0).all() and (packed[g, rows:] == 255).all()

    def test_m_grouped_gemm_masked_dynamic_tile_contracts():
        def reject(message, fn):
            try:
                fn()
            except RuntimeError as exc:
                assert message in str(exc), exc
            else:
                raise AssertionError(f'expected {message}')
            print('rejected', message)

        # Backend selection is latched on import. Both HGCC variants inherit
        # the check-in cache in both phases, just like the LUT worker.
        def worker(code, rtc, disable, **overrides):
            env = dict(os.environ, DG_JIT_USE_HGRTC=rtc, DG_JIT_DISABLE_PCH=disable,
                       PYTHONPATH=os.pathsep.join(os.path.abspath(p) for p in sys.path), **overrides)
            subprocess.run([sys.executable, '-B', '-c', 'import test_fp4_core as fp4; ' + code],
                           env=env, check=True)

        if check_accuracy:
            with tempfile.TemporaryDirectory() as cache:
                worker('fp4._check_mxfp4_backend()', '1', '0', DG_JIT_CACHE_DIR=cache)
            with tempfile.TemporaryDirectory() as cache:
                worker('fp4._check_fp4_output_alignment()', '0', '0', DG_JIT_CACHE_DIR=cache)
        for disable in ('0', '1'):
            worker(f'fp4._check_mxfp4_backend(check_accuracy={bool(check_accuracy)})', '0', disable)
        _check_grouped_fused_graph(check_accuracy=check_accuracy)
        _check_grouped_fused_bounds(reject, check_accuracy=check_accuracy)
        _check_grouped_fused_storage((128, 256, 64, 64, 64, 2), traced, check_accuracy=check_accuracy)
        _check_fp4_four_kernel(reject, traced, check_accuracy=check_accuracy)

    gemm = deep_gemm.m_grouped_fp4_gemm_nt_masked
    sentinel = -1232
    counts = [0, 1, 7, 40]
    mask = torch.tensor(counts, dtype=torch.int32, device='cuda')
    a, b = operand(64), operand(512)
    storage = torch.empty(4 * 64 * 512 + 2, dtype=torch.bfloat16, device='cuda')
    out = storage[2:].view(4, 64, 512)
    assert out.data_ptr() % 4 == 0 and out.data_ptr() % 8 == 4
    with patch.dict(os.environ, DG_USE_MOE_DYNAMIC_TILE='1'):
        config = (deep_gemm.get_num_sms(), 32, 256, 128, 32, 32, 3, (0, 0, 0))
        if lut_only:
            # A valid hit proves the table loaded before we check incompatible entries.
            hit = run('kernel:Static', em=28)
            override = run('kernel:Static', em=28, configs=config)
            bounded = run('kernel:Static', em=28, max_block_n=64)
            if check_accuracy:
                assert hit == (64, 4)
                assert override == (32, 2)
                assert 8 <= bounded[1] <= 16
            fused_scales('dynamic_tile_id:LargeK_G2', 26)
            for em in (24, 25, 33):
                run('dynamic_tile_id:LargeK_G2', em=em)
            return

        # The LUT path and table are cached once per process. Isolate them from other cases.
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / f'{torch.cuda.get_device_name()}_fp4_groupedmasked.lut'
            table.write_text('4 24 512 3072 64 128 128 32 64 1\n'
                             '4 25 512 3072 64 128 96 32 64 3\n'
                             '4 26 512 3072 32 192 128 32 48 3\n'
                             '4 32 512 3072 64 128 128 32 64 3\n')
            env = dict(os.environ, SAIL_DEEPGEMM_LUT_PATH=directory,
                       PYTHONPATH=os.pathsep.join(os.path.abspath(p) for p in sys.path))
            if env.get('DG_JIT_CACHE_DIR'):
                env['DG_JIT_CACHE_DIR'] = os.path.abspath(env['DG_JIT_CACHE_DIR'])
            subprocess.run([sys.executable, '-c',
                            'from test_fp4_core import test_masked_dynamic_tile; '
                            f'test_masked_dynamic_tile({bool(check_accuracy)}, lut_only=True)'],
                           cwd=directory, env=env, check=True)

        fused_scales('kernel:Static, epilogue:Fused', 28,
                     configs=(config[0], 64, 128, 128, 32, 64, 3, config[-1]))
        if check_accuracy:
            signal = torch.zeros(24, device='cuda', dtype=torch.int32)

            def reject(message, target=out, lhs=a, rhs=b, bias=None, **options):
                try:
                    gemm(lhs, rhs, bias, target, mask, 28, **options)
                except RuntimeError as exc:
                    assert message in str(exc), exc
                else:
                    raise AssertionError(f'accepted unsupported {message}')

            reject('enable_sbo_overlap', enable_sbo_overlap=True)
            reject('nonempty signal', signal=signal)
            reject('exceeds max_block_n', configs=config, max_block_n=128)
            reject('max_block_n', max_block_n=16)
            # Reject nonpositive dimensions, partial warps, misaligned K and one-stage pipelines.
            for field, value in [(0, 0), (1, 16), (1, 33), (2, 16), (2, 255),
                                 (3, 0), (3, 96), (4, 0), (5, -1), (6, 1)]:
                bad = (*config[:field], value, *config[field + 1:])
                reject('invalid masked FP4', configs=bad)

            reject('CU count', configs=(config[0] + 1, *config[1:]))
            for tile in [(32, 96, 128, 32, 32, 3), (32, 256, 320, 32, 32, 3),
                         (256, 256, 128, 64, 64, 4), (64, 64, 128, 32, 32, 8388608),
                         (32, 256, 128, 32, 128, 3), (128, 128, 128, 128, 32, 3),
                         (256, 256, 64, 16, 16, 2)]:
                reject('invalid masked FP4 tile', configs=(config[0], *tile, config[-1]))
            for rows, name, key, data in [(64, 'A', 'lhs', a[0]), (512, 'B', 'rhs', b[0])]:
                short = torch.empty((4, 1, rows), device='cuda', dtype=torch.uint16).transpose(1, 2)
                proper = torch.empty((4, rows, 48), dtype=torch.uint16, device='cuda')
                for bad in (short, proper.float(), proper.cpu()):
                    reject(f'invalid masked FP4 {name} scales', **{key: (data, bad)})
            reject('invalid masked FP4 B scales', rhs=(b[0], b[1][:, :64, :1].contiguous()))
            bias = torch.ones((4, 512), device='cuda', dtype=torch.float32)
            reject('invalid masked FP4 tile', bias=bias,
                   configs=(config[0], 32, 192, 128, 32, 48, 3, config[-1]))
            for bad in (bias[:1], bias.bfloat16(), bias.cpu(), bias.T.contiguous().T):
                reject('masked FP4 bias', bias=bad)

            packed = torch.empty((4, 64, 128), device='cuda', dtype=torch.uint8)
            scales = torch.empty((4, 64, 4), device='cuda', dtype=torch.uint16)
            for tile in [(32, 32, 128, 32, 32, 3), (32, 96, 128, 32, 32, 3),
                         (32, 192, 128, 32, 48, 3),
                         (128, 256, 64, 64, 64, 2)]:
                bad = (config[0], *tile, config[-1])
                reject('invalid masked FP4', target=packed, configs=bad, out_scale=scales)

        result = run('kernel:Static', configs=config)
        if check_accuracy:
            assert result == (32, 2)
        bounded = run('kernel:Static', max_block_n=128)
        if check_accuracy:
            assert bounded[1] >= 4
        narrow = run('kernel:Static', em=5, max_block_n=32)
        if check_accuracy:
            assert narrow[1] == 16
        run('kernel:Static', em=22)
        with patch.dict(os.environ, DG_USE_MOE_DYNAMIC_TILE='0'):
            run('kernel:Static', em=28)
        run('dynamic_tile_id:LargeK_G2', em=23, signal=mask[:0])
        run('dynamic_tile_id:LargeK_G2', em=28, out_scale=None)
        saved = out.clone()
        empty = torch.empty((0, 4), device='cuda', dtype=torch.uint16)
        layout = empty.shape, empty.stride()
        run('dynamic_tile_id:LargeK_G2', em=28, out_scale=empty)
        if check_accuracy:
            assert (empty.shape, empty.stride()) == layout
            assert torch.equal(saved, out)
        wider = operand(96)
        for target, source in zip(wider, a):
            target[:, :64].copy_(source)
        a = wider
        out = torch.empty((4, 96, 512), dtype=torch.bfloat16, device='cuda')
        run('dynamic_tile_id:LargeK_G2', em=28)
        if check_accuracy:
            assert torch.equal(saved, out[:, :64])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gemm(a, b, None, out, mask, 28)
            for counts in ([33, 0, 14, 1], [0, 2, 0, 46]):
                a[0].random_(0, 256)
                mask.copy_(torch.tensor(counts, dtype=torch.int32, device='cuda'))
                out.fill_(sentinel)
                graph.replay()
                torch.cuda.synchronize()
                check(out, counts)

        b = operand(513)
        storage = torch.empty(4 * 96 * 513 + 1, dtype=torch.bfloat16, device='cuda')
        out = storage[1:].view(4, 96, 513)
        assert out.data_ptr() % 4 == 2
        run('kernel:Static, epilogue:WithTsm')
        if check_accuracy:
            print('BF16 views passed Static DynamicTile WithTsm')
        _check_masked_min_width(traced, check_accuracy=check_accuracy)
        test_m_grouped_gemm_masked_dynamic_tile_contracts()


def test_m_grouped_gemm_masked(args) -> None:
    num_groups, m, n, k, distribution = args['groups'], args['m'], args['n'], args['k'], args['distribution']
    enable_sbo_overlap = args['enable_sbo_overlap'] if 'enable_sbo_overlap' in args else False
    with_bias = args.get("with_bias", True)
    expected_m_per_group = ceil_div(m, num_groups)
    x, y, masked_m, out, ref_out, signal, max_m = construct_masked_base(num_groups, m, expected_m_per_group, k, n, torch.uint8, distribution, enable_sbo_overlap)
    bias = torch.randn((num_groups, n), device='cuda', dtype=torch.float) if with_bias else None
    if bias is not None:
        ref_out = (ref_out.float() + bias.unsqueeze(1)).to(torch.bfloat16)
    result = deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked(x, y, bias, out, masked_m, expected_m_per_group, enable_sbo_overlap=enable_sbo_overlap, signal=signal)

    if enable_sbo_overlap:
        block_m, threshold = result
        check_signal(num_groups, max_m, block_m, threshold, signal, masked_m)

    for j in range(num_groups):
        diff = calc_diff(out[j, :masked_m[j].item()], ref_out[j, :masked_m[j].item()])
        if (masked_m[j] != 0):
            if diff >= 0.001:
                print(f"ref_out[{j}]:", ref_out[j, :masked_m[j].item()])
                print(f"out[{j}]:", out[j, :masked_m[j].item()])
            assert diff < 0.001, f'{expected_m_per_group=}, {k=}, {n=}, {j=}, masked_m={masked_m[j]}, {num_groups=}, {diff:.5f}'
    print(f"Passed with acc_check. diff: {diff}\n")
    return


def construct_grouped_masked(num_groups: int, max_m: int, expected_m_per_group: int, k: int, n: int, distribution: str,
                             enable_sbo_overlap: bool = False, with_bias: bool = True, enable_act_and_quant_fusing: bool = False):
    tensor_device = 'cuda' if get_ref_backend() == "device" else 'cpu'
    # Construct mask
    list_m =  construct_group_m_list(distribution, num_groups, max_m, is_mask=True, em=expected_m_per_group)
    masked_m = torch.tensor(list_m, device=tensor_device, dtype=torch.int)
    max_m = max(128, find_next_power_of_2(list_m))
    assert masked_m.amax().item() <= max_m, f"max masked_m={masked_m.amax().item()}, allowed max_m={max_m}"
    
    x = torch.randn((num_groups, max_m, k), device=tensor_device, dtype=torch.bfloat16)
    y = torch.randn((num_groups, n, k), device=tensor_device, dtype=torch.bfloat16)
    if enable_act_and_quant_fusing:
        out = torch.empty((num_groups, max_m, (n // 4)), dtype=torch.uint8, device='cuda')
        out_scale = torch.empty((num_groups, max_m, ceil_div((n // 4), 32)), dtype=torch.uint16, device='cuda')
    else:
        out = torch.empty((num_groups, max_m, n), device=tensor_device, dtype=torch.bfloat16)
    bias = torch.randn((num_groups, n), device='cuda', dtype=torch.float) if with_bias else None

    x_fp4 = []
    x_fp4_scale = []
    y_fp4 = []
    y_fp4_scale = []
    x_ref = []
    y_ref = []
    for i in range(num_groups):
        a, a_scale = quantize_fp4_torch(x[i].cuda())
        b, b_scale = quantize_fp4_torch(y[i].cuda())
        a_dequant = dequantize_fp4_torch(a, a_scale).to(torch.float)
        b_dequant = dequantize_fp4_torch(b, b_scale).to(torch.float)
        x_fp4.append(a)
        x_fp4_scale.append(a_scale)
        y_fp4.append(b)
        y_fp4_scale.append(b_scale)
        x_ref.append(a_dequant)
        y_ref.append(b_dequant)

    x_fp4 = torch.stack(x_fp4, dim=0)
    x_fp4_scale = torch.stack(x_fp4_scale, dim=0)
    _, x_fp4_scale = deep_gemm.preprocess_weights_and_scales(
        deep_gemm.PreprocessMode.MXFP4, False, weight_scale=x_fp4_scale)
    y_fp4 = torch.stack(y_fp4, dim=0)
    y_fp4_scale = torch.stack(y_fp4_scale, dim=0)
    y_fp4, y_fp4_scale = preprocess_weights_and_scales(
        PreprocessMode.MXFP4, False, y_fp4, y_fp4_scale)
    x_ref = torch.stack(x_ref, dim=0)
    y_ref = torch.stack(y_ref, dim=0)

    ref_out = torch.einsum('gmk,gnk->gmn', x_ref, y_ref)
    ref_out = ref_out + bias.unsqueeze(1) if bias is not None else ref_out

    max_signal_size = num_groups * ceil_div(max_m, 64)
    signal = torch.zeros(max_signal_size, dtype=torch.int32, device=tensor_device) if enable_sbo_overlap else torch.empty(0).int()

    if enable_act_and_quant_fusing:
        return (x_fp4.to('cuda'), x_fp4_scale.to('cuda')), (y_fp4.to('cuda'), y_fp4_scale.to('cuda')), bias, masked_m.to('cuda'), out, out_scale, ref_out.to('cuda'), signal.to('cuda'), max_m
    else:
        return (x_fp4.to('cuda'), x_fp4_scale.to('cuda')), (y_fp4.to('cuda'), y_fp4_scale.to('cuda')), bias, masked_m.to('cuda'), out, ref_out.to('cuda'), signal.to('cuda'), max_m

def test_m_grouped_gemm_nopad_loop(num_groups: int = None, m: int = None, n: int = None, k: int = None) -> None:
    print("Running GroupedNoPad GEMM test...")
    if num_groups is not None and m is not None and n is not None and k is not None:
        print(f"Testing with num_groups={num_groups}, m={m * num_groups}, n={n}, k={k}")
        args = {"groups": num_groups, "m": m * num_groups, "n": n, "k": k, "distribution": "uniform"}
        test_m_grouped_gemm_nopad(args)
    else:
        print("Running default test suite...")
        for with_bias in [True, False]:
            for num_groups, expected_m_per_group in ((256, 1), (256, 4), (256, 16), (256, 32), (128, 8), (128, 64), (128, 1024)):
                for k, n in ((256, 768), (512, 128), (2048, 7168), (7168, 4096)):
                    print(f"Testing with num_groups={num_groups}, m={num_groups * expected_m_per_group}, n={n}, k={k}")
                    args = {"groups": num_groups, "m": num_groups * expected_m_per_group, "n": n, "k": k, "distribution": "uniform", "with_bias": with_bias}
                    test_m_grouped_gemm_nopad(args)
    print("Passed\n")

def test_m_grouped_gemm_masked_loop(num_groups: int = None, m: int = None, n: int = None, k: int = None) -> None:
    print("Running GroupedMasked GEMM test...")
    if num_groups is not None and m is not None and n is not None and k is not None:
        print(f"Testing with num_groups={num_groups}, m={m * num_groups}, n={n}, k={k}")
        args = {"groups": num_groups, "m": m * num_groups, "n": n, "k": k, "distribution": "uniform"}
        test_m_grouped_gemm_masked(args)
    else:
        print("Running default test suite...")
        for with_bias in [True, False]:
            for num_groups, expected_m_per_group in ((256, 1), (256, 4), (256, 16), (256, 32), (128, 8), (128, 64), (128, 1024)):
                for k, n in ((256, 768), (512, 128), (2048, 7168), (7168, 4096)):
                    print(f"Testing with num_groups={num_groups}, m={num_groups * expected_m_per_group}, n={n}, k={k}")
                    args = {"groups": num_groups, "m": num_groups * expected_m_per_group, "n": n, "k": k, "distribution": "uniform", "with_bias": with_bias}
                    test_m_grouped_gemm_masked(args)
    print("Passed\n")

def test_gemm_loop(m: int = None, n: int = None, k: int = None) -> None:
    print("Running GEMM test...")
    if m is not None and n is not None and k is not None:
        print(f"Testing with m={m}, n={n}, k={k}")
        args = {"m": m, "n": n, "k": k}
        test_gemm(args)
    else:
        print("Running default test suite...")
        for with_bias in [True, False]:
            for m in (64, 128, 4096):
                for k, n in [(7168, 2112), (1536, 24576), (512, 32768), (16384, 7168), (7168, 4096), (2048, 7168)]:
                    print(f"Testing with m={m}, n={n}, k={k}")
                    args = {"m": m, "n": n, "k": k, "with_bias": with_bias}
                    test_gemm(args)
    print("Passed\n")

def test_m_grouped_gemm_masked_silu_and_mul_post_quant(args) -> None:
    num_groups, m, n, k, distribution, swiglu_limit = args['groups'], args['m'], args['n'], args['k'], args['distribution'], args['swiglu_limit']
    activation_type = args.get('activation_type', 'silu_and_mul')
    enable_sbo_overlap = args['enable_sbo_overlap'] if 'enable_sbo_overlap' in args else False

    expected_m_per_group = ceil_div(m, num_groups)
    x, y, bias, masked_m, out, out_scale, ref_out, signal, max_m = construct_grouped_masked(num_groups, m, expected_m_per_group, k, n, distribution, enable_sbo_overlap, with_bias=False, enable_act_and_quant_fusing=True)

    weight_scale = y[1].contiguous().view(torch.uint8)
    y_interleave = preprocess_weights_and_scales(mode=PreprocessMode.MXFP4, fuse_activation=True, weight=y[0], weight_scale=weight_scale)
    result = deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked(
        x, y_interleave, bias, out, masked_m, expected_m_per_group,
        enable_sbo_overlap=enable_sbo_overlap, signal=signal, out_scale=out_scale,
        swiglu_limit=swiglu_limit, activation_type=activation_type)

    ### Reference
    ref_quant_torch, ref_quant_scale_torch_ = silu_and_mul_post_quant_torch(
        ref_out=ref_out, swiglu_limit=swiglu_limit, activation_type=activation_type)
    _, ref_quant_scale_torch = deep_gemm.preprocess_weights_and_scales(
        deep_gemm.PreprocessMode.MXFP4, False, weight_scale=ref_quant_scale_torch_)

    ### Check
    max_diff, max_diff_scale = 0, 0
    for j in range(num_groups):
        diff = calc_diff(out[j, :masked_m[j].item()], ref_quant_torch[j, :masked_m[j].item()])
        if (masked_m[j] != 0):
            if diff >= 0.0001:
                print(f"ref_out[{j}]:", ref_quant_torch[j, :masked_m[j].item()])
                print(f"out[{j}]:", out[j, :masked_m[j].item()])
            assert diff < 0.0001, f'{expected_m_per_group=}, {k=}, {n=}, {j=}, masked_m={masked_m[j]}, {num_groups=}, {diff:.5f}'
        diff_scale = calc_diff(out_scale[j, :masked_m[j].item()], ref_quant_scale_torch[j, :masked_m[j].item()])
        if (masked_m[j] != 0):
            if diff_scale >= 0.0001:
                print(f"ref_scale_out[{j}]:", ref_quant_scale_torch[j, :masked_m[j].item()])
                print(f"out_scale[{j}]:", out_scale[j, :masked_m[j].item()])
            assert diff_scale < 0.0001, f'{expected_m_per_group=}, {k=}, {n=}, {j=}, masked_m={masked_m[j]}, {num_groups=}, {diff:.5f}'
        max_diff = max(diff, max_diff)
        max_diff_scale = max(diff_scale, max_diff_scale)
    print(f"Passed with acc_check. max_diff: {max_diff}, max_diff_scale: {max_diff_scale}\n")

def test_m_grouped_gemm_masked_silu_and_mul_post_quant_loop(num_groups: int = None, m: int = None, n: int = None, k: int = None) -> None:
    print("Running GroupedMasked GEMM with enable_act_and_quant_fusing test...")
    print("Running default test suite...")
    for num_groups, expected_m_per_group in ((8, 31), (8, 256),):
        for k, n in ((4096, 4096), (8192, 4096), (1024, 4096), (4096, 4032),):
            for swiglu_limit, activation_type in ((0.0, "silu_and_mul"),
                                                  (10.0, "silu_and_mul"),
                                                  (10.0, "silu_and_mul_step")):
                print(f"Testing with num_groups={num_groups}, m={num_groups * expected_m_per_group}, n={n}, k={k}, {activation_type=}")
                args = {"groups": num_groups, "m": num_groups * expected_m_per_group, "n": n, "k": k, "distribution": "uniform", "swiglu_limit": swiglu_limit, "activation_type": activation_type}
                test_m_grouped_gemm_masked_silu_and_mul_post_quant(args)
    print("Passed\n")
        
def construct_grouped_fused(num_groups: int, m: int, k: int, n: int, topk: int, distribution: str, alignment: int,
                           enable_act_and_quant_fusing: bool = False):
    ### 0. prepare input
    score = torch.randn((m, num_groups), device='cuda', dtype=torch.float32)
    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk)
    topk_ids = topk_ids.to(torch.int32)

    x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    y = torch.randn((num_groups, n, k), device='cuda', dtype=torch.bfloat16)

    ### the shape of fusedMoe is same with fusedNoPad
    if enable_act_and_quant_fusing:
        out = torch.empty((m * topk, (n // 4)), device='cuda', dtype=torch.uint8)
        out_scale = torch.empty((m * topk, ceil_div((n // 4), 32)), device='cuda', dtype=torch.uint16)
    else:
        out = torch.empty((m * topk, n), device='cuda', dtype=torch.bfloat16)

    ### 1. do quantization
    x_fp4_tupple = quantize_fp4_torch(x)
    x_fp4 = x_fp4_tupple[0]
    ### no preprocess_mxfp4_scales, padding to even
    x_scale_fp4 = x_fp4_tupple[1]
    if (x_scale_fp4.shape[-1] % 2):
        x_scale_fp4 = torch.nn.functional.pad(x_scale_fp4, (0, 1))
    x_scale_fp4 = x_scale_fp4.view(torch.uint16) 

    y_fp4_tuple = (torch.empty((num_groups, n, x_fp4.shape[-1]), device='cuda', dtype=torch.uint8), torch.empty((num_groups, n, x_fp4_tupple[1].shape[-1]), device='cuda', dtype=torch.uint8))
    y_scale = []
    for i in range(num_groups):
        y_fp4_tuple[0][i], y_fp4_tuple[1][i] = quantize_fp4_torch(y[i])
        y_scale.append(y_fp4_tuple[1][i])
    y_fp4 = y_fp4_tuple[0]
    y_scale_fp4_ = torch.stack(y_scale, dim=0)
    y_fp4, y_scale_fp4 = preprocess_weights_and_scales(
        PreprocessMode.MXFP4, False, y_fp4, y_scale_fp4_)

    ### 2. calculate reference output
    ### the fused epilogue reference needs the pre-activation gemm result in float32
    ref_dtype = torch.float32 if enable_act_and_quant_fusing else torch.bfloat16
    k_ = x_fp4.shape[-1]
    sfk_ = x_fp4_tupple[1].shape[-1]
    x_fp4_ = x_fp4.view(m, -1, k_).repeat(1, topk, 1).reshape(-1, k_)
    x_scale_fp4_ = x_fp4_tupple[1].view(m, -1, sfk_).repeat(1, topk, 1).reshape(-1, sfk_)
    ref_out = torch.empty((m * topk, n), dtype=ref_dtype, device=x.device)
    topk_ids_ = topk_ids.view(-1)
    for i in range(y_fp4.shape[0]):
        mask = (topk_ids_ == i)
        if mask.sum():
            ref_out_group = dequantize_fp4_torch(x_fp4_[mask], x_scale_fp4_[mask]).to(ref_dtype) @ dequantize_fp4_torch(y_fp4[i], y_scale_fp4_[i]).to(ref_dtype).transpose(0, 1)
            ref_out[mask] = ref_out_group

    ### 3. return
    if enable_act_and_quant_fusing:
        return (x_fp4, x_scale_fp4), (y_fp4, y_scale_fp4), topk_ids, out, out_scale, ref_out
    return (x_fp4, x_scale_fp4), (y_fp4, y_scale_fp4), topk_ids, out, ref_out

def test_m_grouped_gemm_fused(args) -> None:
    num_groups, m, n, k, topk, distribution = args['groups'], args['m'], args['n'], args['k'], args['topk'], args['distribution']
    x, y, topk_ids, out, ref_out = construct_grouped_fused(num_groups, m, k, n, topk, distribution, 1)

    config, m_rows, expert_ids_and_cumsum, sorted_token_ids, aligned_num_m_blocks, inv_perm, expert_ids = (
        moe_align_block_size(x[0], y[0], topk_ids, False)
    )
    deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_fused(x, y, out, m_rows, expert_ids_and_cumsum, sorted_token_ids, aligned_num_m_blocks, config)

    valid = inv_perm >= 0
    assert torch.equal(valid, ((topk_ids >= 0) & (topk_ids < num_groups)).flatten())
    out = out.index_select(0, inv_perm[valid].long())
    ref_out = ref_out[valid]
    diff = calc_diff(out, ref_out)
    if diff >= 0.001:
        print("ref_out:", ref_out)
        print("out:", out)
        torch.testing.assert_close(out, ref_out, rtol=1e-3, atol=1e-4)
    assert diff < 0.001, f'{m=}, {k=}, {n=}, {diff:.5f}'
    print(f"Passed with acc_check. diff: {diff}\n")
    return

def test_m_grouped_gemm_fused_loop(num_groups: int = None, m: int = None, n: int = None, k: int = None, topk: int = None) -> None:
    print("Running GroupedFused GEMM test...")
    if num_groups is not None and m is not None and n is not None and k is not None and topk is not None:
        print(f"Testing with num_groups={num_groups}, m={m}, n={n}, k={k}, topk={topk}")
        args = {"groups": num_groups, "m": m, "n": n, "k": k, "topk": topk, "distribution": "uniform"}
        test_m_grouped_gemm_fused(args)
    else:
        print("Running default test suite...")
        ### derived from glm5 tp16
        for num_groups, topk, m in ((256, 8, 16), (256, 1, 16 * 8), (256, 8, 64), (256, 1, 64 * 8), (256, 8, 256), (256, 1, 256 * 8), (256, 8, 2048), (256, 1, 2048 * 8), ):
            for k, n in ((6144, 256), ):
                print(f"Testing with num_groups={num_groups}, m={m}, n={n}, k={k}, topk={topk}")
                args = {"groups": num_groups, "m": m, "n": n, "k": k, "topk": topk, "distribution": "uniform"}
                test_m_grouped_gemm_fused(args)
    print("Passed\n")

def test_m_grouped_gemm_fused_silu_and_mul_post_quant(args) -> None:
    num_groups, m, n, k, topk, distribution, swiglu_limit = args['groups'], args['m'], args['n'], args['k'], args['topk'], args['distribution'], args['swiglu_limit']
    activation_type = args.get('activation_type', 'silu_and_mul')
    x, y, topk_ids, out, out_scale, ref_out = construct_grouped_fused(
        num_groups, m, k, n, topk, distribution, 1, enable_act_and_quant_fusing=True)

    weight_scale = y[1].contiguous().view(torch.uint8)
    y_interleave = preprocess_weights_and_scales(mode=PreprocessMode.MXFP4, fuse_activation=True, weight=y[0], weight_scale=weight_scale)

    config, m_rows, expert_ids_and_cumsum, sorted_token_ids, aligned_num_m_blocks, inv_perm, expert_ids = (
        moe_align_block_size(x[0], y[0], topk_ids, False, enable_act_and_quant_fusing=True)
    )
    deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_fused(
        x, y_interleave, out, m_rows, expert_ids_and_cumsum, sorted_token_ids,
        aligned_num_m_blocks, config, out_scale=out_scale, swiglu_limit=swiglu_limit,
        activation_type=activation_type)

    ### Reference
    ref_quant_torch, ref_quant_scale_torch_ = silu_and_mul_post_quant_torch(
        ref_out=ref_out, swiglu_limit=swiglu_limit, activation_type=activation_type)
    _, ref_quant_scale_torch = deep_gemm.preprocess_weights_and_scales(
        deep_gemm.PreprocessMode.MXFP4, False, weight_scale=ref_quant_scale_torch_)

    ### Check
    valid = inv_perm >= 0
    assert torch.equal(valid, ((topk_ids >= 0) & (topk_ids < num_groups)).flatten())
    route_order = inv_perm[valid].long()
    ref_quant_torch = ref_quant_torch[valid]
    ref_quant_scale_torch = ref_quant_scale_torch.view(torch.int16)[valid].view(torch.uint16)
    out = out.index_select(0, route_order)
    out_scale = out_scale.view(torch.int16).index_select(0, route_order).view(torch.uint16)
    diff = calc_diff(out, ref_quant_torch).item()
    diff_scale = calc_diff(out_scale, ref_quant_scale_torch).item()
    if diff >= 0.00001 or diff_scale >= 0.00001:
        print("ref_out:", ref_quant_torch)
        print("out:", out)
        print("ref_out_scale:", ref_quant_scale_torch)
        print("out_scale:", out_scale)
        torch.testing.assert_close(out, ref_quant_torch, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(out_scale, ref_quant_scale_torch, rtol=1e-3, atol=1e-4)
    assert diff < 0.00001, f'{m=}, {n=}, {k=}, {topk=}, {diff:.5f}'
    assert diff_scale < 0.00001, f'{m=}, {n=}, {k=}, {topk=}, {diff_scale:.5f}'
    print(f"Passed with acc_check. {diff=}, {diff_scale=}\n")

def test_m_grouped_gemm_fused_silu_and_mul_post_quant_loop(num_groups: int = None, m: int = None, n: int = None, k: int = None, topk: int = None) -> None:
    print("Running GroupedFused GEMM with enable_act_and_quant_fusing test...")
    if num_groups is not None and m is not None and n is not None and k is not None and topk is not None:
        print(f"Testing with num_groups={num_groups}, m={m}, n={n}, k={k}, topk={topk}")
        args = {"groups": num_groups, "m": m, "n": n, "k": k, "topk": topk, "distribution": "uniform", "swiglu_limit": 0.0}
        test_m_grouped_gemm_fused_silu_and_mul_post_quant(args)
    else:
        print("Running default test suite...")
        ### gemm1 shapes: n is 2 * intermediate_size (gate & up)
        for num_groups, topk, m in ((8, 8, 16), (8, 8, 256), (32, 4, 512)):
            for k, n in ((4096, 4096), (4096, 1024)):
                for swiglu_limit, activation_type in ((0.0, "silu_and_mul"),
                                                      (10.0, "silu_and_mul"),
                                                      (10.0, "silu_and_mul_step")):
                    print(f"Testing with num_groups={num_groups}, m={m}, n={n}, k={k}, topk={topk}, {swiglu_limit=}, {activation_type=}")
                    args = {"groups": num_groups, "m": m, "n": n, "k": k, "topk": topk, "distribution": "uniform", "swiglu_limit": swiglu_limit, "activation_type": activation_type}
                    test_m_grouped_gemm_fused_silu_and_mul_post_quant(args)
    print("Passed\n")

def test_m_grouped_gemm_nopad_silu_and_mul_post_quant(args) -> None:
    num_groups, m, n, k, distribution, swiglu_limit = args['groups'], args['m'], args['n'], args['k'], args['distribution'], args['swiglu_limit']
    activation_type = args.get('activation_type', 'silu_and_mul')
    bias = None

    m, x, y, m_indices, _, _ = construct_nopad_base(num_groups, m, k, n, torch.uint8, distribution, 1)
    out = torch.empty((m, (n // 4)), dtype=torch.uint8, device='cuda')
    out_scale = torch.empty((m, ceil_div((n // 4), 32)), dtype=torch.uint16, device='cuda')
    ### calculate ref_out in float32 dtype
    ref_out = torch.empty((m, n), device='cuda', dtype=torch.float32)
    for group_idx in range(num_groups):
        mask = (m_indices == group_idx)
        if mask.sum() == 0: continue

        a_q, a_s = x[0][mask], x[1].contiguous().view(torch.uint8)[mask]
        b_q, b_s = y[0][group_idx], y[1].contiguous().view(torch.uint8)[group_idx]

        a_dq = dequantize_fp4_torch(a_q, a_s).to(torch.float)
        b_dq = dequantize_fp4_torch(b_q, b_s).to(torch.float)

        ref_out[mask] = a_dq @ b_dq.t()
    ref_out = torch.where((m_indices == -1).unsqueeze(1), torch.zeros_like(ref_out), ref_out)

    weight_scale = y[1].contiguous().view(torch.uint8)
    y_interleave = preprocess_weights_and_scales(mode=PreprocessMode.MXFP4, fuse_activation=True, weight=y[0], weight_scale=weight_scale)

    deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_nopad(
        x, y_interleave, bias, out, m_indices, out_scale=out_scale,
        swiglu_limit=swiglu_limit, activation_type=activation_type)

    ### Reference
    ref_quant_torch, ref_quant_scale_torch_ = silu_and_mul_post_quant_torch(
        ref_out=ref_out, swiglu_limit=swiglu_limit, activation_type=activation_type)
    _, ref_quant_scale_torch = deep_gemm.preprocess_weights_and_scales(
        deep_gemm.PreprocessMode.MXFP4, False, weight_scale=ref_quant_scale_torch_)

    ### Check
    diff = calc_diff(out, ref_quant_torch).item()
    diff_scale = calc_diff(out_scale, ref_quant_scale_torch).item()
    if diff >= 0.00001 or diff_scale >= 0.00001:
        print("ref_out:", ref_quant_torch)
        print("out:", out)
        print("ref_out_scale:", ref_quant_scale_torch)
        print("out_scale:", out_scale)
        torch.testing.assert_close(out, ref_quant_torch, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(out_scale, ref_quant_scale_torch, rtol=1e-3, atol=1e-4)
    assert diff < 0.00001, f'{m=}, {k=}, {n=}, {diff:.5f}'
    assert diff_scale < 0.00001, f'{m=}, {k=}, {n=}, {diff_scale:.5f}'
    print(f"Passed with acc_check. {diff=}, {diff_scale=}\n")

def test_m_grouped_gemm_nopad_silu_and_mul_post_quant_loop(num_groups: int = None, m: int = None, n: int = None, k: int = None) -> None:
    print("Running GroupedNoPad GEMM with enable_act_and_quant_fusing test...")
    print("Running default test suite...")
    # DPSKV4FLASH(N4096K4096E256TOPK6) DPSKV4PRO(N6144K7168E384TOPK6)
    for num_groups, expected_m_per_group in ((4, 256), ):
        for k, n in ((4096, 4096), ):
            for swiglu_limit, activation_type in ((0.0, "silu_and_mul"),
                                                  (10.0, "silu_and_mul"),
                                                  (10.0, "silu_and_mul_step")):
                print(f"Testing with num_groups={num_groups}, m={num_groups * expected_m_per_group}, n={n}, k={k}, {activation_type=}")
                args = {"groups": num_groups, "m": num_groups * expected_m_per_group, "n": n, "k": k, "distribution": "uniform", "swiglu_limit": swiglu_limit, "activation_type": activation_type}
                test_m_grouped_gemm_nopad_silu_and_mul_post_quant(args)
    print("Passed\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process target function api test.")
    parser.add_argument('--TestDynamicTile', action='store_true', help='Run the focused MXFP4 check-in case')
    parser.add_argument('--func', default=None, choices=["DenseGemm", "GroupedNoPad", "GroupedMasked", "GroupedFused", "GroupedMaskedSiluAndMulPostQuant", "GroupedNoPadSiluAndMulPostQuant", "GroupedFusedSiluAndMulPostQuant"], required=False, help='target test func')
    parser.add_argument('--num_groups', type=int, help='Number of groups for Grouped GEMM')
    parser.add_argument('--m', type=int, help='M dimension')
    parser.add_argument('--n', type=int, help='N dimension')
    parser.add_argument('--k', type=int, help='K dimension')
    args = parser.parse_args()
    if args.TestDynamicTile:
        test_masked_dynamic_tile()
        raise SystemExit(0)
    test_mxfp4_preprocessing()

    num_groups = args.num_groups
    m, n, k = args.m, args.n, args.k

    if args.func is not None:
        if args.func in ['GroupedNoPad']:
            test_m_grouped_gemm_nopad_loop(num_groups, m, n, k)

        if args.func in ['GroupedMasked']:
            test_m_grouped_gemm_masked_loop(num_groups, m, n, k)

        if args.func in ['DenseGemm']:
            test_gemm_loop(m, n, k)

        if args.func in ['GroupedFused']:
            test_m_grouped_gemm_fused_loop(m, n, k)

        if args.func in ['GroupedMaskedSiluAndMulPostQuant']:
            test_m_grouped_gemm_masked_silu_and_mul_post_quant_loop(num_groups, m, n, k)

        if args.func in ['GroupedNoPadSiluAndMulPostQuant']:
            test_m_grouped_gemm_nopad_silu_and_mul_post_quant_loop(num_groups, m, n, k)

        if args.func in ['GroupedFusedSiluAndMulPostQuant']:
            test_m_grouped_gemm_fused_silu_and_mul_post_quant_loop(num_groups, m, n, k)
    else:
        test_m_grouped_gemm_nopad_loop(num_groups, m, n, k)
        test_m_grouped_gemm_masked_loop(num_groups, m, n, k)
        test_gemm_loop(m, n, k)
        test_m_grouped_gemm_fused_loop(m, n, k)
