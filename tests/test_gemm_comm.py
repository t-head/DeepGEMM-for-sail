"""Distributed GEMM+RS correctness and optional matched PCCL benchmarking.

Run with torchrun --standalone --nproc-per-node=2 (or 1, 4, 8). All validation,
Graph replay, state reuse and timing for BF16 and both FP8 quantizations live here.
"""

import argparse
from contextlib import nullcontext
from datetime import timedelta
from functools import partial
import json
import os
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm import get_workspace_for_gemm_reduce_scatter, fp8_gemm_nt_reduce_scatter


def get_packet_rows(local_m):
    return 4 if local_m < 8 else (8 if local_m < 16 else 16)


def packet_map(m, n, world, tile_n=0, tile_m=0, compact_min_m=0, *, owner_rows=False):
    """Recover logical rows/columns from the PPU0015 MMA packet layout."""
    lm = m // world
    rows = get_packet_rows(lm)
    aligned = lm % rows == 0 or lm < 3
    row = torch.arange(lm, device='cuda')[:, None]
    tiny_compact = world >= 8 and (
        lm == 1 and 64 <= lm * tile_n <= 256
        or lm == 2 and 64 <= lm * tile_n <= 256 and lm * tile_n % 64 == 0
        or lm == 3 and 128 <= lm * tile_n <= 256
        or tile_m <= 2 * m and (lm == 3 or lm < 3 and lm * tile_n > 256)
    )
    if world > 2 and m <= tile_m and (tiny_compact or (not aligned and m >= compact_min_m)):
        assert tile_n > 0, 'compact source check requires selected BN'
        col = torch.arange(n, device='cuda')[None, :]
        base = col // tile_n * tile_n
        width = torch.minimum(torch.full_like(base, tile_n), n - base)
        tile_elements = (lm * tile_n + 63) // 64 * 64
        return (base // tile_n * tile_elements + row * width + col % tile_n).reshape(-1)
    if not aligned and not owner_rows:
        row = row + dist.get_rank() * lm % rows
    col = torch.arange(n, device='cuda')[None, :]
    atom = (row // rows) * (n // 16) + col // 16
    lane = (row % (4 if rows == 4 else 8)) * 4 + (col % 8) // 2
    if rows == 4:
        lane = lane + (col % 16) // 8 * 16
        word = 0
    elif rows == 8:
        word = (col % 16) // 8
    else:
        word = (row % 16) // 8 + (col % 16) // 8 * 2
    return (atom * rows * 16 + word * 64 + lane * 2 + col % 2).reshape(-1)


def can_align_owner_rows(m, world, tile_m):
    lm = m // world
    tiles = (lm + tile_m - 1) // tile_m
    return (world > 2 and lm >= tile_m and lm % 16 != 0
            and tiles * world == (m + tile_m - 1) // tile_m
            and tiles * tile_m <= (lm + 30) // 16 * 16)


def fp8_packet_map(m, n, world, tile_n, tile_m, warp_m, channelwise):
    owner_rows = channelwise and can_align_owner_rows(m, world, tile_m)
    return packet_map(m, n, world, tile_n, tile_m, warp_m, owner_rows=owner_rows)


def bf16_packet_map(m, n, k, world, config):
    tile, wk = config
    _, bm, bn, bk, wm, _, stages, _ = tile
    compact_min = 16 if (world > 4 and m < wm and get_packet_rows(m // world) > 4
                         and wk == bk and k // bk >= 3 * stages) else wm
    return packet_map(m, n, world, bn, bm, compact_min, owner_rows=can_align_owner_rows(m, world, bm))


def completed_calls(buffer):
    return buffer._completed.item() >> 32


def source_exact(buffer, partial, index, *, include_own=True, sources=None):
    """Check canonical rounded BF16 source packets in the active workspace phase."""
    if buffer.world == 1:
        return None  # TP1 runs the native GEMM without packet staging.
    m, n = partial.shape
    if sources is None:
        sources = [torch.empty_like(partial) for _ in range(buffer.world)]
        dist.all_gather(sources, partial)
    expected = torch.stack([p.chunk(buffer.world)[buffer.rank] for p in sources])
    phase = (completed_calls(buffer) - 1) & 1
    lm = m // buffer.world
    rows = get_packet_rows(lm)
    packet_rows = max(lm, 4) if lm % rows == 0 or lm < 3 else (lm + 2 * rows - 2) // rows * rows
    actual = buffer._slots[phase, :buffer.world * packet_rows * n].reshape(buffer.world, -1)[:, index]
    actual = actual.reshape_as(expected)
    if not include_own:
        peers = [source for source in range(buffer.world) if source != buffer.rank]
        actual, expected = actual[peers], expected[peers]
        if buffer.world == 2 and lm % rows != 0 and not torch.equal(actual, expected):
            # Split BF16 computes and stores one complete owner submatrix.
            # Its peer packets begin at that owner's first row.
            owner_index = packet_map(m, n, buffer.world, owner_rows=True)
            peer_slots = buffer._slots[phase, :buffer.world * packet_rows * n].view(buffer.world, -1)[peers[0]]
            return bool(torch.equal(peer_slots[owner_index].reshape_as(expected), expected))
    return bool(torch.equal(actual, expected))



def source_sum_reference(partial, *, sources=None):
    """Independent FP64 reference from native rounded BF16 source partials."""
    world, rank = dist.get_world_size(), dist.get_rank()
    if sources is None:
        sources = [partial] if world == 1 else [torch.empty_like(partial) for _ in range(world)]
        if world > 1:
            dist.all_gather(sources, partial)
    values = torch.stack([p.chunk(world)[rank] for p in sources]).double()
    total, absolute = values.sum(0), values.abs().sum(0)
    additions = world - 1
    gamma32 = additions * 2.0**-24 / (1 - additions * 2.0**-24)
    gamma64 = additions * 2.0**-53 / (1 - additions * 2.0**-53)
    absolute_upper = absolute / (1 - gamma64)
    # The finite FP32 forward-error theorem excludes intermediate overflow.
    if not bool(torch.isfinite(absolute_upper).all()) or not bool(
        (absolute_upper * (1 + gamma32) <= torch.finfo(torch.float32).max).all()
    ):
        raise RuntimeError('source-sum fixture needs separate nonfinite/FP32-overflow validation')
    sum_error = (gamma32 + gamma64) * absolute_upper
    # Any FP32 summation order, followed by one RN BF16 conversion. The tiny
    # absolute term covers the final BF16 subnormal rounding interval.
    bound = sum_error + 2.0**-8 * (total.abs() + sum_error) + 2.0**-134
    return total, bound, sum_error


def source_sum_matches(result, reference):
    """Return an order-independent elementwise bound check and its worst ratio."""
    total, bound, sum_error = reference
    actual = result.double()
    finite = torch.isfinite(actual)
    # BF16 may legitimately overflow even when the FP32 source sum cannot.
    threshold = 2.0**128 - 2.0**119
    allowed_inf = (torch.isposinf(actual) & (total + sum_error >= threshold)) | (
        torch.isneginf(actual) & (total - sum_error <= -threshold)
    )
    error = (actual - total).abs()
    accepted = (finite & (error <= bound)) | allowed_inf
    ratio = torch.where(allowed_inf, torch.zeros_like(error), error / bound)
    return bool(accepted.all()), float(ratio.max())


def bf16_source_reference(a, b, out, selected):
    """Reuse native MMA, including the recorded K-warp accumulation order."""
    tile, warp_k = selected
    block_k = tile[3]
    if warp_k == block_k:
        deep_gemm.bf16_gemm_nt(a, b, out, configs=tile)
        return
    groups = (a.shape[1] + block_k - 1) // block_k
    warps = block_k // warp_k
    operands = [torch.nn.functional.pad(x, (0, groups * block_k - x.shape[1]))
                .view(x.shape[0], groups, warps, warp_k) for x in (a, b)]
    accumulator, partial = (torch.empty_like(out, dtype=torch.float32) for _ in range(2))
    config = (*tile[:3], warp_k, *tile[4:7], (0, 0, 0))
    for warp in range(warps):
        lhs, rhs = (x[:, :, warp, :].contiguous().view(x.shape[0], groups * warp_k) for x in operands)
        deep_gemm.bf16_gemm_nt(lhs, rhs, partial, configs=config)
        # Match WarpKReduce: warp zero adds the other FP32 partials in order.
        if warp == 0:
            accumulator.copy_(partial)
        else:
            accumulator.add_(partial)
    out.copy_(accumulator)


def check_partial_rounding(lhs, rhs, partial, output, buffer, fused, tile_n, tile_m, warp_m, *, index=None):
    """Cancellation distinguishes rounded own BF16 from an FP32 shortcut."""
    bf16 = isinstance(lhs, torch.Tensor)
    x, sx = (lhs, None) if bf16 else lhs
    w, sw = (rhs, None) if bf16 else rhs
    native = deep_gemm.bf16_gemm_nt if bf16 else deep_gemm.fp8_gemm_nt
    m, n = partial.shape
    if index is None:
        index = packet_map(m, n, buffer.world, tile_n, tile_m, warp_m)
    lm, rank, world = m // buffer.world, buffer.rank, buffer.world
    own = slice(rank * lm, (rank + 1) * lm)
    peer_owner = (rank - 1) % world
    peer = slice(peer_owner * lm, (peer_owner + 1) * lm)
    tags = []
    for sign in (1, -1):
        x.zero_()
        w.zero_()
        if not bf16:
            sx.fill_(1)
            sw.fill_(1)
        x[own, 0].fill_(sign)
        x[own, 1].fill_(sign / 16)
        x[peer, 0].fill_(-sign)
        w[:, 0].fill_(1)
        w[:, 1].fill_(1 / 32)
        native(lhs, rhs, partial)
        expected = torch.zeros_like(partial)
        expected[own].fill_(sign)
        expected[peer].fill_(-sign)
        if not torch.equal(partial, expected):
            raise RuntimeError('cancellation fixture did not produce native rounded partials')
        buffer._slots.fill_(float('nan'))
        output.fill_(123)
        torch.cuda.synchronize()
        dist.barrier()
        fused()
        torch.cuda.synchronize()
        if (bool(output.count_nonzero())
                or source_exact(buffer, partial, index, include_own=not (bf16 and world == 2)) is False):
            raise RuntimeError('fusion changed native BF16 partial rounding')
        tags.append('own-rounding-positive' if sign > 0 else 'own-rounding-negative')
    return tags


def measure(function, divisor, args):
    for _ in range(args.warmup):
        function()
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters):
        function()
    end.record()
    end.synchronize()
    elapsed = torch.tensor([start.elapsed_time(end) * 1000 / args.iters / divisor], device='cuda')
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return float(elapsed.item())


def make_configs(tile):
    return (deep_gemm.get_num_sms(), *tile, (0, 0, 0)) if tile is not None else None


def gemm_rs_config(quantization, *args, **kwargs):
    kind = quantization if quantization in ('bf16', 'bf16_nn') else f'fp8_{quantization}'
    return deep_gemm._C._gemm_comm_gemm_rs_config(kind, *args, **kwargs)


def launch_configured_gemm_rs(prefix, lhs, rhs, out, workspace, config):
    """Use the recorded tile in tests, including TP1's native GEMM path."""
    if workspace.world > 1 or prefix == 'bf16_nn':
        entry = getattr(deep_gemm._C, f'_gemm_comm_{prefix}_gemm_rs')
        m = lhs.size(0) if isinstance(lhs, torch.Tensor) else lhs[0].size(0)
        entry(lhs, rhs.T if prefix == 'bf16_nn' else rhs, out, workspace._context, m, config)
    elif isinstance(lhs, torch.Tensor):
        bf16_source_reference(lhs, rhs, out, config)
    else:
        deep_gemm.fp8_gemm_nt(lhs, rhs, out, configs=config)


def check_config_guards():
    world = dist.get_world_size()
    sm_budget = deep_gemm.get_num_sms()
    try:
        deep_gemm.set_num_sms(1)
        for kind in ('blockwise', 'channelwise'):
            assert gemm_rs_config(kind, 8, 7168, 3072, world)[0] == 1
    finally:
        deep_gemm.set_num_sms(sm_budget)
    # Wide direct-send tiles must leave room for operands after warp splitting.
    promotion = os.environ.get('DG_FP8_CHANNELWISE_PROMOTION') == '1'
    for tp, m, n, k in ((2, 54, 36864, 8192), (4, 112, 26112, 6144), (4, 112, 26112, 4096)):
        _, bm, bn, _, wm, wn, _, _ = gemm_rs_config('channelwise', m, n, k, tp)
        warps = (bm // wm) * (bn // wn)
        warps_per_engine = (warps + 7) // 8
        fragments = 2 if promotion and k > 4096 else 1
        limit = min(256, 512 // warps_per_engine // 8 * 8)
        assert fragments * (wm * wn // 32) < limit, (tp, bm, bn, wm, wn)
    invalid = [
        ('blockwise', (32, 96, 128, 16, 16, 2)),
        ('blockwise', (32, 64, 256, 16, 16, 2)),
        ('channelwise', (32, 64, 32, 16, 16, 2)),
        ('bf16', (16, 64, 128, 0, 16, 2)),
        ('bf16_nn', (64, 96, 64, 32, 32, 2)),
    ]
    # BN96 is legal with a K-major weight but cannot form whole NN swizzle planes.
    gemm_rs_config('bf16', 32, 272, 768, world, configs=make_configs((64, 96, 64, 32, 32, 2)))
    if world in (4, 8) and sm_budget == 39:
        # Staged NN sends can cover these projections without splitting warps across ranks or padding N.
        for m, n, k in ((65536, 512, 24576 // world), (1024, 8192, 10240 // world)):
            tile, _ = gemm_rs_config('bf16_nn', m, n, k, world)
            _, _, bn, _, wm, _, _, _ = tile
            assert (m // world) % wm == 0 and n % bn == 0, tile
        if torch.cuda.get_device_name() == 'ZW-M890P' and os.getenv('DG_BF16_ADAPTIVE') != '0':
            # Preserve two waves for long K and aligned sends when communication dominates.
            tile, _ = gemm_rs_config('bf16_nn', 4096, 1536, 65536 // world, world)
            cus, bm, bn, *_ = tile
            assert ((4096 + bm - 1) // bm) * ((1536 + bn - 1) // bn) <= 2 * cus, tile
            if world == 8:
                tile, _ = gemm_rs_config('bf16_nn', 4096, 1536, 2048, world)
                assert (4096 // world) % tile[1] == 0, tile
    if world == 2 and sm_budget == 39:
        # Each warp has one owner, with space left for staged sends.
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        capacity = max(props.shared_memory_per_block, props.shared_memory_per_block_optin)
        for m in (4096, 8192):
            tile, _ = gemm_rs_config('bf16_nn', m, 2048, 1024, world)
            _, _, _, _, wm, _, _, smem = tile
            assert (m // world) % wm == 0 and smem[0] < capacity, tile
        if props.name == 'ZW-M890P' and os.getenv('DG_BF16_ADAPTIVE') != '0':
            # Use spare CUs in a single wave, keep a full grid in one wave and avoid a third.
            for m, n, k, minimum, waves in ((1024, 1024, 16384, 32, 1), (1024, 1280, 16384, 32, 1),
                                            (1024, 2560, 8192, 32, 1), (2048, 1536, 8192, 1, 2),
                                            (4096, 1280, 16384, 1, 2), (4096, 1536, 32768, 1, 2)):
                tile, _ = gemm_rs_config('bf16_nn', m, n, k, world)
                cus, bm, bn, *_ = tile
                tiles = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
                assert minimum <= tiles <= waves * cus, tile
        # Both grids fit one wave when communication preserves the aligned tile.
        for m, n, k in ((256, 2560, 8192), (2048, 1280, 16384)):
            tile, _ = gemm_rs_config('bf16_nn', m, n, k, world)
            _, bm, bn, *_ = tile
            assert ((m + bm - 1) // bm) * ((n + bn - 1) // bn) <= sm_budget, tile
        # The split-M refinement proposes BN224 from a legal BN128 seed.
        tile, _ = gemm_rs_config('bf16_nn', 400, 8192, 1024, world)
        assert tile[2] == 32 or tile[2] % 64 == 0, tile
    if world == 1:
        invalid.append(('blockwise', (32, 192, 128, 16, 48, 2)))
    for kind, tile in invalid:
        try:
            gemm_rs_config(kind, 32, 272, 768, world, configs=make_configs(tile))
        except RuntimeError:
            pass
        else:
            raise RuntimeError(f'{kind} accepted invalid tile {tile}')


def check_workspace_guards():
    world, rank = dist.get_world_size(), dist.get_rank()
    if world > 1:
        try:
            get_workspace_for_gemm_reduce_scatter(dist.group.WORLD, 32 + rank, 16)
        except ValueError as error:
            if 'same workspace capacities' not in str(error):
                raise
        else:
            raise RuntimeError('different workspace capacities were accepted')


def check_public_api():
    cases = [
        (get_workspace_for_gemm_reduce_scatter, (dist.group.WORLD, 32, 272), {}, 'tile_policy'),
        (fp8_gemm_nt_reduce_scatter, (None, None, None), {'workspace': None}, 'configs'),
        (deep_gemm.bf16_gemm_nt_reduce_scatter, (None, None, None), {'workspace': None}, 'configs'),
        (deep_gemm.bf16_gemm_nn_reduce_scatter, (None, None, None), {'workspace': None}, 'configs'),
    ]
    for function, args, kwargs, keyword in cases:
        try:
            function(*args, **kwargs, **{keyword: None})
        except TypeError as error:
            if keyword not in str(error):
                raise
        else:
            raise RuntimeError(f'{function.__name__} accepted the removed {keyword} keyword')


def check_bf16_nn(workspace):
    from utils import check_bf16_comm_contract

    # Small integer products give an exact reference even with a partial K tile.
    rng = torch.Generator(device='cuda').manual_seed(137 + workspace.rank)
    a = torch.randint(-2, 3, (3 * workspace.world, 96), device='cuda', generator=rng).bfloat16()
    b = torch.randint(-2, 3, (96, 80), device='cuda', generator=rng).bfloat16()
    out = a.new_empty((3, 80))
    assert deep_gemm.bf16_gemm_nn_reduce_scatter(a, b, out, workspace=workspace) is None
    expected = source_sum_reference((a.float() @ b.float()).bfloat16())[0].bfloat16()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    check_bf16_comm_contract(deep_gemm.bf16_gemm_nn_reduce_scatter, a, b, workspace, expected)
    check_bf16_comm_contract(deep_gemm.bf16_gemm_nt_reduce_scatter, a, b.T.contiguous(), workspace, expected)


def check_output_alignment():
    world = dist.get_world_size()
    if world == 1:
        return
    m, n, k = world, 48, 640
    ws = get_workspace_for_gemm_reduce_scatter(dist.group.WORLD, m, n)
    for quantization in ('bf16', 'blockwise', 'channelwise'):
        bf16 = quantization == 'bf16'
        item = dict(m=m, n=n, k=k, tp=world, data_type=torch.bfloat16 if bf16 else torch.float8_e4m3fn,
                    quant_type='channel' if quantization == 'channelwise' else 'block')
        lhs, rhs, out = replay_inputs(item)
        out = torch.empty(out.numel() + 1, dtype=out.dtype, device=out.device)[1:].view_as(out)
        operation = deep_gemm.bf16_gemm_nt_reduce_scatter if bf16 else fp8_gemm_nt_reduce_scatter
        prefix, selected = replay_config(item)
        for call in (partial(operation, lhs, rhs, out, workspace=ws),
                     partial(launch_configured_gemm_rs, prefix, lhs, rhs, out, ws, selected)):
            try:
                call()
            except RuntimeError as error:
                if '16-byte aligned' not in str(error):
                    raise
            else:
                raise RuntimeError(f'{quantization} GEMM/RS accepted a misaligned output')


def check_public_output_overlap():
    world = dist.get_world_size()
    a = torch.ones((32 * world, 128), dtype=torch.bfloat16, device='cuda')
    b = torch.ones((128, 128), dtype=a.dtype, device=a.device)
    ws = get_workspace_for_gemm_reduce_scatter(dist.group.WORLD, a.size(0), 128)
    outputs = [a[:32]]
    if ws.buffer is not None:
        outputs.append(ws.buffer[:32 * 128 * 2].view(torch.bfloat16).view(32, 128))
    for out in outputs:
        out.fill_(1)
        calls = [partial(deep_gemm.bf16_gemm_nt_reduce_scatter, a, b, out, workspace=ws),
                 partial(deep_gemm.bf16_gemm_nn_reduce_scatter, a, b, out, workspace=ws)]
        if world > 1:
            selected = gemm_rs_config('bf16', a.size(0), b.size(0), a.size(1), world)
            calls.append(partial(launch_configured_gemm_rs, 'bf16', a, b, out, ws, selected))
        for call in calls:
            try:
                call()
            except RuntimeError as error:
                if 'must not overlap' not in str(error):
                    raise
            else:
                raise RuntimeError('GEMM/RS accepted an overlapping output')
        if not bool((out == 1).all()):
            raise RuntimeError('GEMM/RS modified an overlapping output')


def check_recorded_launch_guards():
    world, rank = dist.get_world_size(), dist.get_rank()
    if world == 1:
        item = dict(m=1024, n=4096, k=768, tp=1, layout='nn', data_type=torch.bfloat16)
        for override in (dict(configs=[deep_gemm.get_num_sms(), 64, 64, 128, 32, 32, 3]), dict(warp_k=64)):
            try:
                replay_case({**item, **override}, check_accuracy=False)
            except ValueError as error:
                if 'TP1 NN' not in str(error):
                    raise
            else:
                raise AssertionError(f'TP1 NN accepted {override}')
        return
    m, n, k = 4 * world, 272, 768
    item = dict(m=m, n=n, k=k, tp=world, data_type=torch.float8_e4m3fn, quant_type='block')
    lhs, rhs, out = replay_inputs(item)
    ws = get_workspace_for_gemm_reduce_scatter(dist.group.WORLD, m, n)
    entry = deep_gemm._C._gemm_comm_fp8_blockwise_gemm_rs
    selected = gemm_rs_config('blockwise', m, n, k, world, configs=make_configs((32, 64, 128, 16, 16, 2)))
    smaller = get_workspace_for_gemm_reduce_scatter(dist.group.WORLD, m - 1, n)
    compile_only = deep_gemm._C._GemmRSContext(ws.device.index, rank, world, m, n, None, ws._state)
    invalid_bn = (*selected[:2], 96, *selected[3:])
    for context, config, message in (
        (smaller._context, selected, 'workspace capacity'),
        (compile_only, selected, 'requires allocated workspace storage'),
        (ws._context, invalid_bn, 'blockwise BN'),
    ):
        try:
            entry(lhs, rhs, out, context, m, config)
        except RuntimeError as error:
            if message not in str(error):
                raise
        else:
            raise RuntimeError(f'GEMM/RS replay did not reject {message}')


def replay_inputs(item):
    m, n, k, world = (int(item[key]) for key in ('m', 'n', 'k', 'tp'))
    a = torch.empty((m, k), dtype=item['data_type'], device='cuda')
    layout = item.get('layout', 'nt')
    if layout != 'nt' and not (layout == 'nn' and a.dtype == torch.bfloat16):
        raise ValueError('GEMM/RS supports NT and BF16 NN')
    # The source-rounding fixtures address logical B[N,K]. Keep NN storage packed [K,N].
    b = a.new_empty((k, n)).T if layout == 'nn' else a.new_empty((n, k))
    out = torch.empty((m // world, n), dtype=torch.bfloat16, device='cuda')
    if a.dtype == torch.bfloat16:
        return a, b, out
    channelwise = item.get('quant_type', 'block') == 'channel'
    sa = torch.empty((m, 1 if channelwise else k // 128), device='cuda')
    sb = torch.empty((n, 1) if channelwise else ((n + 127) // 128, k // 128), device='cuda')
    return (a, sa), (b, sb), out


def fill_inputs(lhs, rhs, seed):
    generator = torch.Generator(device='cuda').manual_seed(seed)
    fp8 = isinstance(lhs, tuple)
    for data in (lhs[0], rhs[0]) if fp8 else (lhs, rhs):
        data.copy_(torch.randn(data.shape, device='cuda', generator=generator).to(data.dtype))
    if fp8:
        for scales in (lhs[1], rhs[1]):
            scales.copy_(torch.rand(scales.shape, device='cuda', generator=generator) * 0.09 + 0.01)


def case_launcher(prefix, lhs, rhs, out, workspace, selected):
    if selected is not None:
        return partial(launch_configured_gemm_rs, prefix, lhs, rhs, out, workspace, selected)
    if prefix == 'bf16_nn':
        return partial(deep_gemm.bf16_gemm_nn_reduce_scatter, lhs, rhs.T, out, workspace=workspace)
    operation = deep_gemm.bf16_gemm_nt_reduce_scatter if prefix == 'bf16' else fp8_gemm_nt_reduce_scatter
    return partial(operation, lhs, rhs, out, workspace=workspace)


def replay_config(item):
    m, n, k, world = (int(item[key]) for key in ('m', 'n', 'k', 'tp'))
    bf16 = item['data_type'] == torch.bfloat16
    quantization = 'channelwise' if item.get('quant_type') == 'channel' else 'blockwise'
    prefix = 'bf16' if bf16 else f'fp8_{quantization}'
    raw = item.get('configs')
    if item.get('layout') == 'nn':
        if world == 1 and (raw is not None or 'warp_k' in item):
            raise ValueError('TP1 NN GEMM/RS uses native GEMM and does not support configs or warp_k')
        prefix = 'bf16_nn'
    configs = (*raw, (0, 0, 0)) if raw is not None else None
    selected = deep_gemm._C._gemm_comm_gemm_rs_config(prefix, m, n, k, world, configs=configs)
    if bf16 and 'warp_k' in item:
        selected = (selected[0], int(item['warp_k']))
    return prefix, selected


def precompile_case(item):
    """Compile one rank without a process group, peer allocation or collective launch."""
    if not (os.environ.get('HGGC_WARM_UP') or deep_gemm.get_compile_mode() == 1):
        raise ValueError('GEMM/RS precompilation requires compile-only mode')
    lhs, rhs, out = replay_inputs(item)
    prefix, selected = replay_config(item)
    bf16 = isinstance(lhs, torch.Tensor)
    if item['tp'] == 1:
        if prefix == 'bf16_nn':
            ctx = deep_gemm._C._GemmRSContext(torch.cuda.current_device(), 0, 1, item['m'], item['n'], None, None)
            deep_gemm._C._bf16_gemm_nn_reduce_scatter(lhs, rhs.T, out, ctx)
        elif bf16 and 'warp_k' in item:
            bf16_source_reference(lhs, rhs, out, selected)
        else:
            raw = item.get('configs')
            if bf16:
                deep_gemm.bf16_gemm_nt(lhs, rhs, out, configs=selected[0] if raw is not None else None)
            else:
                deep_gemm.fp8_gemm_nt(lhs, rhs, out, configs=selected if raw is not None else None)
        return dict(passed=True, compile_only=True)
    # State has six metadata words; launch=False never dereferences them.
    state = torch.empty(6, dtype=torch.int64, device='cuda')
    entry = getattr(deep_gemm._C, f'_gemm_comm_{prefix}_gemm_rs')
    ctx = deep_gemm._C._GemmRSContext(torch.cuda.current_device(), item.get('rank', 0), item['tp'],
                                       item['m'], item['n'], None, state)
    entry(lhs, rhs.T if prefix == 'bf16_nn' else rhs, out, ctx, item['m'], selected, launch=False)
    if item.get('rank', 0) == 0:
        partial = torch.empty((item['m'], item['n']), dtype=out.dtype, device='cuda')
        native = deep_gemm.bf16_gemm_nt if bf16 else deep_gemm.fp8_gemm_nt
        native(lhs, rhs, partial)  # Cancellation uses native automatic tiles.
        if bf16:
            bf16_source_reference(lhs, rhs, partial, selected)
        else:
            deep_gemm.fp8_gemm_nt(lhs, rhs, partial, configs=selected if selected[2] != 192 else None)
    return dict(passed=True, compile_only=True)


def replay_case(item, workspace=None, *, check_accuracy=True):
    """Replay a host-shape dump; peer pointers and epochs are rebuilt collectively."""
    tp = int(item['tp'])
    if 'LOCAL_RANK' not in os.environ and (os.environ.get('HGGC_WARM_UP') or deep_gemm.get_compile_mode() == 1):
        return precompile_case(item)
    if tp != int(os.environ.get('WORLD_SIZE', '1')) or 'LOCAL_RANK' not in os.environ:
        raise ValueError(f'GEMM/RS replay requires torchrun --nproc-per-node={tp}')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group('nccl', timeout=timedelta(seconds=180))
    graph = None
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if tp != world:
            raise ValueError('dump TP must match the replay process group')
        m, n, k = (int(item[key]) for key in ('m', 'n', 'k'))
        bf16 = item['data_type'] == torch.bfloat16
        channelwise = item.get('quant_type', 'block') == 'channel'
        if item['data_type'] not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError('GEMM/RS replay supports BF16 and FP8 E4M3')
        ws = workspace or get_workspace_for_gemm_reduce_scatter(dist.group.WORLD, m, n)
        if m > ws.num_max_rows or n > ws.num_max_cols:
            raise ValueError('GEMM/RS replay case exceeds workspace capacity')
        lhs, rhs, out = replay_inputs(item)
        a, b = (lhs, rhs) if bf16 else (lhs[0], rhs[0])
        a.zero_()
        b.zero_()
        if not bf16:
            sa, sb = lhs[1], rhs[1]
            sa.fill_(1)
            sb.fill_(1)
        partial = torch.empty((m, n), dtype=out.dtype, device='cuda')
        recorded = item.get('configs') is not None or (bf16 and 'warp_k' in item)
        prefix, selected = replay_config(item)
        if bf16:
            tile = selected[0]
            index = bf16_packet_map(m, n, k, world, selected)
        else:
            tile = selected
            index = fp8_packet_map(m, n, world, tile[2], tile[1], tile[4], channelwise)
        call = case_launcher(prefix, lhs, rhs, out, ws, selected if recorded else None)

        def native_reference():
            if bf16:
                if world == 1 and not recorded:
                    deep_gemm.bf16_gemm_nt(a, b, partial)
                else:
                    bf16_source_reference(a, b, partial, selected)
            else:
                # Native blockwise excludes the fused BN192 scale adapter.
                deep_gemm.fp8_gemm_nt(lhs, rhs, partial, configs=tile if tile[2] != 192 and (world > 1 or recorded) else None)
        compile_only = bool(os.environ.get('HGGC_WARM_UP')) or deep_gemm.get_compile_mode() == 1
        call()  # Warm up outside capture, or compile the requested kernel only.
        if compile_only or not check_accuracy:
            return dict(passed=True, compile_only=compile_only)
        tags = check_partial_rounding(lhs, rhs, partial, out, ws, call, tile[2], tile[1], tile[4], index=index) if world > 1 else []
        capture_repeats = 3
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(capture_repeats):
                call()
        if world > 1:
            expected_epoch = completed_calls(ws)
        checks = len(tags)
        for trial in range(3):
            fill_inputs(lhs, rhs, 6011 * trial + rank)
            if trial > 0:
                a.zero_()
            if trial == 1:
                a[:, 0] = (torch.arange(m, device='cuda') % 8 + 1).to(a.dtype)
                b[:, 0] = (torch.arange(n, device='cuda') % 16 - 8).to(b.dtype)
            native_reference()
            reference = source_sum_reference(partial)
            # Replay first so eager cannot supply this trial's packets or output.
            for invoke, count in ((graph.replay, capture_repeats), (call, 1)):
                out.fill_(float('nan'))
                invoke()
                torch.cuda.synchronize()
                if world > 1:
                    expected_epoch += count
                    epoch = completed_calls(ws)
                    assert epoch == expected_epoch, (item, rank, trial, 'epoch', epoch, expected_epoch)
                own_packet = not (bf16 and world == 2)
                exact = (source_exact(ws, partial, index, include_own=own_packet)
                         if world > 1 else torch.equal(out, partial))
                valid, ratio = source_sum_matches(out, reference)
                if not own_packet:
                    valid &= torch.equal(out, reference[0].float().to(out.dtype))
                assert exact and valid, (item, rank, trial, exact, ratio)
                checks += 1
        print('GEMM_RS_REPLAY_PASS', rank, item, checks, flush=True)
        return dict(passed=True, checks=checks)
    finally:
        try:
            if graph is not None:
                graph.reset()
            # --disable_acc still executes asynchronously; retire it before cleanup.
            torch.cuda.synchronize()
        finally:
            if owns_group:
                dist.destroy_process_group()


def benchmark_case(item, workspace, args):
    """Time fused GEMM/RS and native GEMM + PCCL on matched inputs and graphs."""
    lhs, rhs, out = replay_inputs(item)
    fill_inputs(lhs, rhs, 30041 + workspace.rank)
    prefix, selected = replay_config(item)
    raw = item.get('configs') is not None or 'warp_k' in item
    fused = case_launcher(prefix, lhs, rhs, out, workspace, selected if raw else None)
    native = deep_gemm.bf16_gemm_nt if isinstance(lhs, torch.Tensor) else deep_gemm.fp8_gemm_nt
    partial_out = torch.empty((item['m'], item['n']), dtype=out.dtype, device=out.device)
    reduced = torch.empty_like(out)

    def gemm():
        native(lhs, rhs, partial_out)

    def rs():
        if workspace.world == 1:
            reduced.copy_(partial_out)
        else:
            dist.reduce_scatter_tensor(reduced, partial_out)

    def baseline():
        gemm()
        if workspace.world > 1:
            rs()

    methods = dict(fused=fused, gemm=gemm, pccl_rs=rs, baseline_rs=baseline)
    graphs = {}
    try:
        for name, operation in methods.items():
            operation()
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(args.capture_repeats):
                    operation()
            graphs[name] = graph
        samples = {name: [] for name in methods}
        names = list(methods)
        for round_index in range(args.rounds):
            shift = round_index % len(names)
            for name in names[shift:] + names[:shift]:
                samples[name].append(measure(graphs[name].replay, args.capture_repeats, args))
        row = {key: item[key] for key in ('quant_type', 'm', 'n', 'k', 'tp')}
        row.update({name + '_us': statistics.median(values) for name, values in samples.items()})
        row['speedup'] = row['baseline_rs_us'] / row['fused_us']
        return row
    finally:
        torch.cuda.synchronize()
        for graph in graphs.values():
            graph.reset()


def selected_cases(args, world):
    from utils import parse_deepgemm_string_re, read_cmds_from_file

    if args.caselist:
        return read_cmds_from_file(str(args.caselist))
    if args.smoke:
        from checkin.run_checkin import gemm_rs_smoke_cases
        return [parse_deepgemm_string_re(spec) for spec in gemm_rs_smoke_cases(world)]
    quantizations = {
        'both': ('blockwise', 'channelwise'),
        'all': ('blockwise', 'channelwise', 'bf16'),
    }.get(args.quantization, (args.quantization,))
    cases = []
    for quantization in quantizations:
        dtype = torch.bfloat16 if quantization == 'bf16' else torch.float8_e4m3fn
        layout = {'blockwise': 'block', 'channelwise': 'channel', 'bf16': 'non_quantized'}[quantization]
        for m in dict.fromkeys(map(int, args.ms.split(','))):
            case = dict(gemm_type='GemmReduceScatter', data_type=dtype, quant_type=layout,
                        m=m, n=args.n, k=args.k // world, tp=world)
            if args.tile is not None:
                case['configs'] = make_configs(args.tile)[:7]
            cases.append(case)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true', help='run the representative correctness cases')
    mode.add_argument('--benchmark', action='store_true', help='validate and time a shape sweep')
    mode.add_argument('--caselist', type=Path, help='replay recorded GEMM/RS cases')
    parser.add_argument('--quantization', choices=('blockwise', 'channelwise', 'bf16', 'both', 'all'))
    parser.add_argument('--tile', nargs=6, type=int, metavar=('BM', 'BN', 'BK', 'WM', 'WN', 'STAGES'))
    parser.add_argument('--ms')
    parser.add_argument('--n', type=int)
    parser.add_argument('--k', type=int, help='K before TP splitting')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iters', type=int, default=30)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--capture-repeats', type=int, default=16)
    parser.add_argument('--output', type=Path, default=Path('tmp/gemm_comm/reduce-scatter.json'))
    args = parser.parse_args()
    if not args.caselist and not args.benchmark and all(
        value is None for value in (args.quantization, args.tile, args.ms, args.n, args.k)
    ):
        args.smoke = True
    args.quantization = args.quantization or 'both'
    args.ms = args.ms or '8,16,32,64,128,256,512,1024,2048,4096'
    args.n = 7168 if args.n is None else args.n
    args.k = 24576 if args.k is None else args.k
    world = int(os.environ['WORLD_SIZE'])
    if world not in (1, 2, 4, 8) or args.k <= 0 or args.k % world:
        parser.error('TP must be 1, 2, 4 or 8 and the original K must be divisible by TP')
    if args.benchmark and min(args.warmup, args.iters, args.rounds, args.capture_repeats) < 1:
        parser.error('benchmark counts must be positive')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', timeout=timedelta(seconds=180))
    try:
        shape_cases = selected_cases(args, world)
        if not shape_cases or any(item['gemm_type'] != 'GemmReduceScatter' or item['tp'] != world for item in shape_cases):
            raise ValueError('caselist must contain GEMM/RS cases with matching TP')
        without_symmetric_memory = (
            patch.dict(sys.modules, {'torch.distributed._symmetric_memory': None}) if world == 1 else nullcontext()
        )
        with without_symmetric_memory:
            ws = None
            if args.smoke:
                check_public_api()
                check_config_guards()
                check_workspace_guards()
                check_output_alignment()
                check_public_output_overlap()
                check_recorded_launch_guards()
                ws = get_workspace_for_gemm_reduce_scatter(dist.group.WORLD, 1024, 4096)
                if world == 1:
                    assert ws.buffer is None and ws.handle is None and ws._state is None
                ws.reset_state()
                check_bf16_nn(ws)
                # Exercise the explicit replay path's capacity guard.
                oversized = dict(shape_cases[-1], n=ws.num_max_cols + 16)
                try:
                    replay_case(oversized, ws)
                except ValueError as error:
                    if 'workspace capacity' not in str(error):
                        raise
                else:
                    raise AssertionError('replay accepted an undersized workspace')
            results = []
            for item in shape_cases:
                m, n = item['m'], item['n']
                if ws is None or m > ws.num_max_rows or n > ws.num_max_cols:
                    ws = None  # Replay and timings retire outstanding work before resizing.
                    ws = get_workspace_for_gemm_reduce_scatter(dist.group.WORLD, m, n)
                replay_case(item, ws)
                if args.benchmark:
                    results.append(benchmark_case(item, ws, args))
            if args.benchmark and dist.get_rank() == 0:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(results, indent=2) + '\n')
                print(args.output, flush=True)
        dist.barrier()
    finally:
        torch.cuda.synchronize()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
