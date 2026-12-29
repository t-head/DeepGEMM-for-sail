"""AllGather/QKV correctness and complete-operation performance comparisons."""
import argparse
from contextlib import ExitStack
from datetime import timedelta
import gc
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time
from unittest.mock import patch
import weakref

import torch
import torch.distributed as dist
import torch.nn.functional as F
import deep_gemm


def quantize_activation(source, mode):
    # Match SGLang's order of operations at FP8 rounding boundaries.
    if mode == "channelwise":
        return deep_gemm.per_token_cast_to_fp8(source, gran_k=source.size(1))
    groups = source.float().view(source.size(0), -1, 128)
    amax = groups.abs().amax(dim=-1).clamp_min_(1e-10)
    multiplier = 448.0 / amax
    codes = (groups * multiplier.unsqueeze(-1)).clamp_(-448, 448)
    return codes.to(torch.float8_e4m3fn).view_as(source), amax * (1.0 / 448.0)


def make_weight(n, k, mode, generator):
    source = torch.randn((n, k), generator=generator, device="cuda", dtype=torch.bfloat16)
    if mode == "bf16":
        return source
    if mode == "channelwise":
        return quantize_activation(source, mode)
    source = source.float()
    padded = (n + 127) // 128 * 128
    blocks = F.pad(source, (0, 0, 0, padded - n)).view(padded // 128, 128, k // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-4) / 448
    codes = (blocks / scale[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return codes.reshape(padded, k)[:n].contiguous(), scale.contiguous()


def check_output(actual, expected):
    """Keep the original relative L2 and elementwise normalized tolerances."""
    if torch.equal(actual, expected):
        return
    target, delta = expected.float(), actual.float() - expected.float()
    rms = target.square().mean().sqrt().clamp_min(1e-12)
    relative = float(delta.norm() / target.norm().clamp_min(1e-12))
    maximum = float((delta.abs() / (0.02 * (rms + target.abs()))).amax())
    assert math.isfinite(relative) and relative <= 0.005, relative
    assert math.isfinite(maximum) and maximum <= 1.0, maximum


def finish(args, records):
    results = [None] * dist.get_world_size()
    dist.all_gather_object(results, records)
    if dist.get_rank() == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(validation="PASS", rank_results=results), indent=2) + "\n")
        print("ALL_GATHER_PASS", len(records), flush=True)



def inspect_config(mode, *args, **kwargs):
    kind = mode if mode in ("bf16", "bf16_nn") else "fp8_" + mode
    return deep_gemm._C._gemm_comm_gemm_ag_config(kind, *args, **kwargs)


def workspace(group, mode, m, n, k, route="auto", *, chunk_rows=0, compute_sms=0):
    fixed = (m, n, k) if mode != "bf16" and n is not None else None
    capacity = (None, None) if fixed else (m, k)
    if route == "auto" and not compute_sms:
        return deep_gemm.get_workspace_for_all_gather_gemm(group, *capacity, mode=mode, fixed_shape=fixed)
    # Test-only overrides still participate in the common collective check.
    tile = None
    if route == "rank_tail":
        tile = (deep_gemm.get_num_sms(), 192, 256, 128, 48, 64, 4, (0, 0, 0))
        route = "packet"
    elif route == "wide_prefill":
        # A four-CU budget exercises whole-shard scheduling with a small test matrix.
        tile = (4, 64, 64, 128, 32, 32, 2, (0, 0, 0))
        route, chunk_rows = "native", m // group.size()
    if not chunk_rows and route in ("native", "packet"):
        rows = m // group.size()
        chunk_rows = min(rows, 128) if route == "native" else rows
    cls = deep_gemm.GemmAllGatherWorkspace
    ws = cls.__new__(cls)
    ws._initialize(group, *capacity, mode, fixed, backend=route, compute_sms=compute_sms,
                   tile=tile, chunk_rows=chunk_rows)
    return ws


def execute(ws, mode, x, weight, output, *, layout="nt", **kwargs):
    name = f'{"bf16" if mode == "bf16" else "fp8"}_all_gather_gemm_{layout}'
    if kwargs:
        # Only replay and explicit-tile validation use the private tuning API.
        op = getattr(deep_gemm._C, "_" + name)
        op(x, weight, output, ws._context, **kwargs)
        return
    op = getattr(deep_gemm, name)
    assert op(x, weight, output, workspace=ws) is None


def check_offset_output(ws, lhs, rhs, out):
    guard = torch.full((out.numel() + 2,), 17, device=out.device, dtype=out.dtype)
    offset = guard[1:-1].view_as(out)
    assert offset.is_contiguous() and offset.data_ptr() % 4 == 2
    # Peer retirement updates these flags asynchronously. Bracket the
    # snapshots so neither the preceding nor the next call can mutate them.
    dist.barrier(group=ws.group)
    before = [counter.clone() for counter in ws._storage.counters]
    try:
        deep_gemm.fp8_all_gather_gemm_nt(lhs, rhs, offset, workspace=ws)
    except ValueError as error:
        assert "4-byte-aligned" in str(error)
    else:
        raise AssertionError("accepted a misaligned BF16 output")
    assert bool((guard == 17).all()), "rejection changed output or guards"
    assert len(before) == len(ws._storage.counters)
    unchanged = all(torch.equal(a, b) for a, b in zip(before, ws._storage.counters))
    dist.barrier(group=ws.group)
    assert unchanged, "rejection changed protocol state"


def check_workspace_mismatch(group):
    """Run on TP2 under the process-group timeout, before any symmetric allocation."""
    import torch.distributed._symmetric_memory as symm

    rank = group.rank()
    cases = [
        ("bf16", 64, None, 512, "ce" if rank else "auto", 0),
        ("channelwise" if rank else "blockwise", 64, None, 512, "auto", 0),
        ("channelwise", 64, 128 if rank else None, 512, "auto", 0),
        ("blockwise", 64, 128 + 128 * rank, 512, "auto", 0),
        ("bf16", 64 + rank, None, 512, "ce", 0),
        ("bf16", 64.0 if rank else 64, None, 512, "auto", 0),
        ("bf16", 64, None, 512, "auto", rank),
    ]
    with patch.object(symm, "rendezvous", side_effect=AssertionError("unexpected rendezvous")), \
            tempfile.TemporaryDirectory() as directory, \
            patch.dict(os.environ, SAIL_DEEPGEMM_LUT_PATH=directory, DG_INT8_ADAPTIVE="0"):
        # The LUT is loaded once per process. Equal factory arguments can still
        # select incompatible communication plans on different ranks.
        name = torch.cuda.get_device_name()
        lut = Path(directory) / f"{name}_fp8_channelwise_densegemm.lut"
        lut.write_text(f"16 4096 5120 64 {64 if rank else 128} 128 32 32 2\n")
        family = inspect_config("channelwise", 16, 4096, 5120, 2, quantize=True)["family"]
        if deep_gemm.get_num_sms() == 39 and deep_gemm._C._GemmAGContext.has_copy_engine():
            assert family == ("packet" if rank else "peer")
        cases.append(("channelwise", 16, 4096, 5120, "auto", 0))
        for mode, m, n, k, backend, sms in cases:
            try:
                workspace(group, mode, m, n, k, backend, compute_sms=sms)
            except ValueError as error:
                assert "must match on all ranks" in str(error)
            else:
                raise AssertionError("accepted mismatched workspace options")
    # A device without asynchronous copy support on one rank must disable CE for both.
    with patch.object(deep_gemm._C._GemmAGContext, "has_copy_engine", return_value=rank == 0):
        ws = workspace(group, "blockwise", 8, 12288, 512)
        try:
            assert not ws._storage.ce_available and hasattr(ws._storage, "peer_counters")
        finally:
            ws.close()
    dist.barrier(group=group)
    return dict(rejected_mismatches=len(cases), lut_family=family)


def check_large_copy(group, mode):
    """Exercise the Native CE tail across the signed 32-bit byte boundary."""
    rows, n, k = 262145, 128, 8192
    m = rows * group.size()
    assert rows * k > 2**31 and rows * k // 16 < 2**31
    channelwise = mode == "channelwise"
    groups = 1 if channelwise else k // 128
    # E4M3 encodes 1 and 2 as 0x38 and 0x40. Project the last column to
    # cover the last uint4 in each shard without allocating a dense reference.
    a = torch.full((rows, k), 0x38 + 8 * group.rank(), dtype=torch.uint8, device="cuda")
    b = torch.zeros((n, k), dtype=torch.uint8, device="cuda")
    b[:, -1] = 0x38
    lhs = a.view(torch.float8_e4m3fn), torch.ones((rows, groups), device="cuda")
    rhs = b.view(torch.float8_e4m3fn), torch.ones((n if channelwise else 1, groups), device="cuda")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    ws = workspace(group, mode, m, None, k, "ce")
    try:
        execute(ws, mode, lhs, rhs, out)
        for rank, shard in enumerate(out.chunk(group.size())):
            assert bool((shard == rank + 1).all()), "incomplete Native CE shard"
    finally:
        ws.close()
    return dict(precision=mode, shape=(m, n, k), vectors=rows * k // 16)


def reference(raw, weight, output, mode):
    if mode == "bf16":
        torch.mm(raw, weight.T, out=output)
    else:
        deep_gemm.fp8_gemm_nt(quantize_activation(raw, mode), weight, output)


def compile_and_check(ws, mode, source, weight, output, **options):
    previous = deep_gemm.get_compile_mode()
    try:
        deep_gemm._C.set_compile_mode(1)
        execute(ws, mode, source, weight, output, **options)
        assert bool((output == 7).all()), "compile-only changed output"
        assert all(not bool(t.any()) for t in ws._storage.counters), "compile-only advanced epochs"
    finally:
        deep_gemm._C.set_compile_mode(previous)


def replay_case(item, *, check_accuracy=True, compile_only=False):
    """Rebuild one collective from a rank's host parameters on every TP rank."""
    tp = item["tp"]
    if (item["gemm_type"] != "AllGatherGemm" or tp not in (2, 4, 8)
            or tp != int(os.environ.get("WORLD_SIZE", 1)) or "LOCAL_RANK" not in os.environ):
        raise ValueError(f"AllGatherGemm replay requires torchrun --nproc-per-node={tp}")
    modes = {(torch.bfloat16, "non_quantized"): "bf16",
             (torch.float8_e4m3fn, "channel"): "channelwise",
             (torch.float8_e4m3fn, "block"): "blockwise"}
    mode = modes.get((item["data_type"], item["quant_type"]))
    if mode is None or item.get("quantize", 0) not in (0, 1) or (mode == "bf16" and item.get("quantize")):
        raise ValueError("expected BF16 or channel/block FP8 with quantize:0 or 1")
    quantize = mode != "bf16" and bool(item.get("quantize", 1))
    m, n, k = item["m"], item["n"], item["k"]
    if m % tp or min(m, n, k) <= 0:
        raise ValueError("AllGatherGemm requires positive M/N/K and TP-divisible M")
    layout = item.get("layout", "nt")
    if layout != "nt" and not (layout == "nn" and mode == "bf16"):
        raise ValueError("AllGather GEMM supports NT and BF16 NN")
    options = dict(layout=layout)
    if "configs" in item:
        options["configs"] = (*item["configs"], (0, 0, 0))
    if "chunk_rows" in item:
        options["chunk_rows"] = item["chunk_rows"]
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    with ExitStack() as stack:
        if not dist.is_initialized():
            dist.init_process_group("nccl", timeout=timedelta(minutes=10))
            stack.callback(dist.destroy_process_group)
        group = dist.group.WORLD
        if group.size() != tp:
            raise ValueError("dump TP must match the replay process group")
        if "num_sms" in item:
            stack.callback(deep_gemm.set_num_sms, deep_gemm.get_num_sms())
            deep_gemm.set_num_sms(item["num_sms"])
        ws = workspace(group, mode, m, n if quantize else None, k, item.get("backend", "auto"),
                       compute_sms=item.get("compute_sms", 0))
        stack.callback(ws.close)
        rank = group.rank()
        rng = torch.Generator(device=ws.device).manual_seed(939001 + k)
        raw = torch.randn((m, k), device=ws.device, dtype=torch.bfloat16, generator=rng)
        weight = make_weight(n, k, mode, rng.manual_seed(937721 + rank))
        if layout == "nn":
            weight = weight.T.contiguous()
        source = raw.chunk(tp)[rank]
        if mode != "bf16" and not quantize:
            source = tuple(t.chunk(tp)[rank] for t in quantize_activation(raw, mode))
        output = torch.full((m, n), 7, device=ws.device, dtype=torch.bfloat16)
        if compile_only or os.environ.get("HGGC_WARM_UP") or deep_gemm.get_compile_mode() == 1:
            return compile_and_check(ws, mode, source, weight, output, **options)
        execute(ws, mode, source, weight, output, **options)
        if check_accuracy:
            expected = torch.empty_like(output)
            matmul = torch.backends.cuda.matmul
            stack.callback(setattr, matmul, "allow_bf16_reduced_precision_reduction",
                           matmul.allow_bf16_reduced_precision_reduction)
            matmul.allow_bf16_reduced_precision_reduction = False
            reference(raw, weight.T if layout == "nn" else weight, expected, mode)
            check_output(output, expected)


def seed_epoch(ws, mode, x, weight, output, previous, options):
    """Seed the retained producer protocol, including its reader grants."""
    signed = (previous + 2**31) % 2**32 - 2**31
    storage = ws._storage
    m, n, k = output.size(0), output.size(1), x.size(1)
    if mode == "bf16":
        plan = inspect_config(mode, m, n, k, ws.world, options.get("configs"))
        if plan["route"] == "resident":
            tile = tuple(plan["resident"])
            if plan["block_k"] != 16:
                tiles = math.ceil(m / tile[0]) * math.ceil(n / tile[1])
                assert plan["persistent"] or tiles <= ws.num_sms, "unplanned second resident wave"
            carrier = storage.carriers[-1]
            attrs = deep_gemm._C._bf16_all_gather_gemm_nt(x, weight, output, ws._context, launch=False)
            carrier._epochs.fill_(previous)
            carrier._flags.fill_(signed)
            counter = ws.world * carrier._capacity * 16
            if plan["block_k"] == 16:
                # Tiny split-K reuses this line for per-column completions.
                # Completed calls leave even counters, independently of the
                # copy-actor count and the communication epoch's high word.
                completed = carrier._flags.view(torch.int32)[2 * counter:2 * counter + 32]
                completed.zero_()
                if m > 8:
                    columns = n // tile[1]

                    def check_split_k(calls):
                        return (bool(torch.all(carrier._epochs[:attrs[2]] == previous + calls))
                                and bool(torch.all(completed[:columns] == 2 * calls))
                                and not bool(completed[columns:].any()))

                    return check_split_k
            else:
                carrier._flags.view(torch.int64)[counter] = previous * tile[-1]
            return lambda calls: bool(torch.all(carrier._epochs[:attrs[2]] == previous + calls))
        carriers = storage.carriers
        for carrier in carriers:
            carrier._epochs[:1].fill_(previous)
            carrier._flags.fill_(signed)
        if carriers:
            return lambda calls: all(int(carrier._epochs[0]) == previous + calls for carrier in carriers)
        return None
    if not storage.carriers:
        plan = inspect_config(mode, m, n, k, ws.world, quantize=True)
        attrs = deep_gemm._C._fp8_all_gather_gemm_nt(x, weight, output, ws._context, launch=False)
        tile = plan["config"] or inspect_config(mode, m, n, k, ws.world)["config"]
        warps = (tile[1] // tile[4]) * (tile[2] // tile[5])
        useful = (x.size(0) * (x.size(1) // 512) + warps - 1) // warps
        producers = 1 if plan["producer"] == "peer" else min(plan.get("actors", ws.num_sms), attrs[2], useful)
        flags, tickets, counts = storage.peer_counters
        tickets.fill_(previous)
        counts.zero_()
        if producers > 1:
            counts[0] = previous * producers
        flags.view(torch.int32).fill_(signed)
        return lambda calls: bool(torch.all(tickets[:attrs[2]] == previous + calls))
    carrier = storage.carriers[0]
    if not hasattr(carrier, "stage_tickets"):
        carrier._epochs.fill_(previous)
        carrier._flags.fill_(signed)
        offset = ws.world * carrier._capacity * 16
        carrier._flags.view(torch.int64)[offset:offset + 16].zero_()
        return lambda calls: int(carrier._epochs[0]) % 2**32 == (previous + calls) % 2**32
    else:
        stage = carrier.stage_tickets
        carrier._epochs[:1].fill_(previous)
        carrier._flags.fill_(signed)
        stage[:-1].fill_(previous)
        stage[-1:].view(torch.int32)[0] = signed
        return lambda calls: int(carrier._epochs[0]) == previous + calls


def check_case(group, args, mode, shape, route="auto", *, wrap=False, source_offset=0, **options):
    m, n, k = shape
    rank, world = group.rank(), group.size()
    rows = m // world
    generator = torch.Generator(device="cuda")
    weights = torch.Generator(device="cuda").manual_seed(937721 + rank * 37 + k)
    weight = make_weight(n, k, mode, weights)
    ws = workspace(group, mode, m, n, k, route)
    raw = torch.empty((m, k), device="cuda", dtype=torch.bfloat16)
    # Exercise the 512-byte BF16 vector path; generic reuse checks misalignment.
    prefix = 32
    source_guard = torch.full((rows * k + 512,), 11, device="cuda", dtype=torch.bfloat16)
    if mode == "bf16":
        size = source_guard.element_size()
        prefix += (-(source_guard.data_ptr() + prefix * size) % 512) // size
    prefix += source_offset
    x = source_guard.narrow(0, prefix, rows * k).view(rows, k)
    output_guard = torch.full((m * n + 64,), 13, device="cuda", dtype=torch.bfloat16)
    output = output_guard[32:-32].view(m, n)
    expected = torch.empty_like(output)

    def reject(*unused, **kwargs):
        raise AssertionError("optimized call used a standalone payload collective")

    def fused():
        with ExitStack() as stack:
            for name in ("all_gather", "all_gather_into_tensor"):
                stack.enter_context(patch.object(dist, name, reject))
            execute(ws, mode, x, weight, output, **options)

    generator.manual_seed(939001 + k)
    raw.normal_(generator=generator)
    x.copy_(raw[rank * rows:(rank + 1) * rows])
    reference(raw, weight, expected, mode)
    # Lazy collective workspace setup belongs outside the payload guard.
    execute(ws, mode, x, weight, output, **options)
    fused()
    torch.cuda.synchronize()
    check_output(output, expected)
    if world == 8 and mode != "bf16":
        for carrier in ws._storage.carriers:
            assert carrier._dma_prime is not None, "CE preparation skipped private initialization"
    if mode == "bf16":
        shared = torch.full((max(n * k, m * n),), 17, dtype=torch.bfloat16, device=x.device)
        aliased_weight = shared[:n * k].view(n, k)
        aliased_output = shared[:m * n].view(m, n)
        try:
            execute(ws, mode, x, aliased_weight, aliased_output)
        except ValueError as error:
            assert "alias" in str(error)
        else:
            raise AssertionError("BF16 weight/output alias was accepted")
        assert bool((shared == 17).all()), "rejected operands were modified"
    else:
        shared = torch.full((max(rows * k, m * n),), 17, dtype=torch.bfloat16, device=x.device)
        aliased_input = shared[:rows * k].view(rows, k)
        aliased_output = shared[:m * n].view(m, n)
        try:
            execute(ws, mode, aliased_input, weight, aliased_output)
        except ValueError as error:
            assert "alias" in str(error)
        else:
            raise AssertionError("inline FP8 input/output alias was accepted")
        assert bool((shared == 17).all()), "rejected operands were modified"
        try:
            execute(ws, mode, x, (weight[0], weight[1].to(torch.bfloat16)), output)
        except ValueError as error:
            assert "dtype" in str(error)
        else:
            raise AssertionError("inline FP8 invalid weight scales were accepted")
        config = (deep_gemm.get_num_sms(), 32, 64, 128, 16, 32, 2, (0, 0, 0))
        check_offset_output(ws, x, weight, output)
        try:
            deep_gemm._C._gemm_comm_gemm_ag_config("fp8_" + mode, m, n, k, world, config, quantize=True)
        except RuntimeError as error:
            assert "automatic configs" in str(error)
        else:
            raise AssertionError("quantizing config query silently ignored explicit configs")
        # All BF16-input FP8 producers use vector loads, including native CE and peer.
        tickets = ws._storage.carriers[0]._epochs if ws._storage.carriers else ws._storage.peer_counters[1]
        before = tickets.clone()
        alignment = 8 if mode == "channelwise" else 16
        for offset in (2, 4, 8):
            if offset >= alignment:
                continue
            bad_input = source_guard.narrow(0, offset // x.element_size(), x.numel()).view_as(x)
            try:
                execute(ws, mode, bad_input, weight, output)
            except RuntimeError as error:
                assert f"{alignment}-byte alignment" in str(error)
            else:
                raise AssertionError(f"misaligned BF16 input accepted at byte offset {offset}")
        torch.cuda.synchronize()
        assert torch.equal(tickets, before), "rejected BF16 input advanced its epoch"
        native = ws._context
        torch.cuda.set_device((x.device.index + 1) % world)
        try:
            try:
                ws.close()
            except RuntimeError as error:
                assert "device" in str(error)
            else:
                raise AssertionError("close accepted the wrong current device")
        finally:
            torch.cuda.set_device(x.device.index)
        assert ws._context is native, "rejected close discarded the native operation"
        # A rejected call must leave the next collective invocation usable.
        fused()
        torch.cuda.synchronize()
        check_output(output, expected)
    if mode == "channelwise" and k > 4096:
        # A cancelling dot exposes a mismatch in the native reduction order
        # between the fused and standalone paths.
        raw.fill_(1)
        raw[:, ::8] = 1.125
        source_weight = torch.ones((n, k), dtype=torch.bfloat16, device=x.device)
        source_weight[:, k // 2:] = -1
        source_weight[:, -128:] = 1
        for target, value in zip(weight, quantize_activation(source_weight, mode)):
            target.copy_(value)
        x.copy_(raw[rank * rows:(rank + 1) * rows])
        reference(raw, weight, expected, mode)
        fused()
        torch.cuda.synchronize()
        check_output(output, expected)
    graphs = []
    graph = None
    try:
        for count in (1, 2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(count):
                    fused()
            graphs.append(graph)
        for start in ((1, 2**31 - 3, 2**32 - 3) if wrap else (None,)):
            check_epoch = None if start is None else seed_epoch(ws, mode, x, weight, output, start - 1, options)
            if start is not None:
                assert check_epoch is not None, (type(ws).__name__, mode, shape)
            torch.cuda.synchronize()
            dist.barrier()
            calls = 0
            for step in range(args.steps):
                generator.manual_seed(941003 + step * 101 + k)
                raw.normal_(generator=generator)
                if step % 3 == 0:
                    raw[::rows].zero_()
                    replacement = make_weight(n, k, mode, weights)
                    if mode == "bf16":
                        weight.copy_(replacement)
                    else:
                        for target, value in zip(weight, replacement):
                            target.copy_(value)
                x.copy_(raw[rank * rows:(rank + 1) * rows])
                if rank == step % world:
                    time.sleep(0.003)
                output.fill_(float("nan"))
                graphs[step % 2].replay()
                torch.cuda.synchronize()
                reference(raw, weight, expected, mode)
                check_output(output, expected)
                assert bool((source_guard[:prefix] == 11).all() & (source_guard[prefix + rows * k:] == 11).all())
                assert bool((output_guard[:32] == 13).all() & (output_guard[-32:] == 13).all())
                calls += 1 + step % 2
            if check_epoch is not None:
                assert check_epoch(calls), (start, calls)
        ws.reset_state()
        output.fill_(float("nan"))
        graphs[1].replay()
        torch.cuda.synchronize()
        reference(raw, weight, expected, mode)
        check_output(output, expected)
    finally:
        graphs.clear()
        del graph
        torch.cuda.synchronize()
        ws.close()
    try:
        execute(ws, mode, x, weight, output)
    except RuntimeError as error:
        assert "closed" in str(error)
    else:
        raise AssertionError("closed workspace was accepted")
    return dict(precision=mode, shape=shape, rank=rank, route=route, workspace=type(ws).__name__,
                epoch_wrap=wrap, mixed_graphs=True, changed_weights=True, canaries=True)


def quantize_channelwise_reference(x):
    sf = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-4) / 448
    q = (x / sf).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q, sf.contiguous(), q.float() * sf


def errors(out, golden, world):
    a, b = out.float(), golden.float()
    diff = a - b
    rms = b.square().mean().sqrt().clamp_min(1e-12)
    own = [
        bool(torch.isfinite(a).all()),
        float(diff.norm() / b.norm().clamp_min(1e-12)),
        float((diff.abs() / (0.02 * rms + 0.02 * b.abs())).max()),
    ]
    rows = [None] * world
    dist.all_gather_object(rows, own)
    assert all(v[0] and v[1] <= 0.005 and v[2] <= 1 for v in rows), rows
    return dict(relative_max=max(v[1] for v in rows), scaled_max=max(v[2] for v in rows))


def check_fp8_api(group, mode, k=512, chunk_rows=0):
    """Already-quantized public API retains shape/dtype and alias checks."""
    rank, tp = group.rank(), group.size()
    if mode == "channelwise" and k == 512:
        invalid = (deep_gemm.get_num_sms(), 32, 320, 128, 32, 80, 5, (0, 0, 0))
        try:
            inspect_config("channelwise", 32, 10240, 3072, tp, invalid)
        except RuntimeError as error:
            assert "scale copy" in str(error), str(error)
        else:
            raise AssertionError("accepted a tile with an indivisible scale-copy layout")
    m, n = tp * 3, 144
    rng = torch.Generator(device="cuda").manual_seed(19333)
    raw = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=rng)
    weights = torch.Generator(device="cuda").manual_seed(19711 + rank)
    weight = make_weight(n, k, mode, weights)
    full = quantize_activation(raw, mode)
    lhs = (full[0][rank * 3:(rank + 1) * 3].contiguous(),
           full[1][rank * 3:(rank + 1) * 3].contiguous())
    groups = full[1].size(1)
    padded_scales = torch.empty((3, groups * 2 + 3), device="cuda")
    scales = padded_scales[:, 1:1 + groups * 2:2]
    output = torch.full((m, n), 7, device="cuda", dtype=torch.bfloat16)
    expected = torch.empty_like(output)
    deep_gemm.fp8_gemm_nt(full, weight, expected)
    ws = (workspace(group, mode, m, None, k, "peer", chunk_rows=chunk_rows)
          if chunk_rows else deep_gemm.get_workspace_for_all_gather_gemm(
              group, m, k, mode=mode))
    graph = None
    try:
        deep_gemm._C.set_compile_mode(1)
        try:
            deep_gemm.fp8_all_gather_gemm_nt(lhs, weight, output, workspace=ws)
        finally:
            deep_gemm._C.set_compile_mode(0)
        torch.cuda.synchronize()
        assert bool((output == 7).all()), "compile-only changed output"
        assert deep_gemm.fp8_all_gather_gemm_nt(lhs, weight, output, workspace=ws) is None
        torch.cuda.synchronize()
        check_output(output, expected)
        check_offset_output(ws, lhs, weight, output)
        for invalid in (output.float(), output[:-1], output.T):
            try:
                deep_gemm.fp8_all_gather_gemm_nt(lhs, weight, invalid, workspace=ws)
            except (ValueError, RuntimeError):
                pass
            else:
                raise AssertionError("invalid FP8 output was accepted")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            deep_gemm.fp8_all_gather_gemm_nt(lhs, weight, output, workspace=ws)
        ws.reset_state()
        raw.normal_(generator=rng)
        full = quantize_activation(raw, mode)
        lhs[0].copy_(full[0][rank * 3:(rank + 1) * 3])
        lhs[1].copy_(full[1][rank * 3:(rank + 1) * 3])
        deep_gemm.fp8_gemm_nt(full, weight, expected)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        check_output(output, expected)
        storage = ws._storage
        carrier = storage.carriers[0] if storage.carriers else None
        tickets = carrier._epochs if carrier else storage.peer_counters[1]
        before = tickets.clone()
        if carrier:
            # Three rows per rank force the partial-tile uint4 staging path.
            bad_storage = torch.empty(lhs[0].numel() + 8, device=lhs[0].device, dtype=lhs[0].dtype)
            for offset in (1, 2, 4, 8):
                bad_codes = bad_storage.narrow(0, offset, lhs[0].numel()).view_as(lhs[0])
                assert bad_codes.is_contiguous() and bad_codes.data_ptr() % 16 == offset
                try:
                    deep_gemm.fp8_all_gather_gemm_nt((bad_codes, lhs[1]), weight, output, workspace=ws)
                except RuntimeError as error:
                    assert "16-byte alignment" in str(error)
                else:
                    raise AssertionError(f"misaligned FP8 input accepted at byte offset {offset}")
            torch.cuda.synchronize()
            assert torch.equal(tickets, before), "rejected FP8 CE view advanced protocol"
            deep_gemm.fp8_all_gather_gemm_nt(lhs, weight, output, workspace=ws)
            torch.cuda.synchronize()
            check_output(output, expected)
            before = tickets.clone()
        peers = [storage.handles[-1].get_buffer(rank, (3 * groups,), torch.float32)
                 for rank in range(group.size())]
        payloads = carrier._views if carrier else [
            storage.handles[-1].get_buffer(rank, (3 * k,), torch.uint8) for rank in range(group.size())]
        for storage in payloads:
            alias = storage.view(torch.uint8).reshape(-1)[:3 * k].view(torch.float8_e4m3fn).view(3, k)
            for _ in range(2):
                try:
                    deep_gemm.fp8_all_gather_gemm_nt((alias, lhs[1]), weight, output, workspace=ws)
                except ValueError as error:
                    assert "alias workspace" in str(error)
                else:
                    raise AssertionError("workspace alias was accepted")
                assert torch.equal(tickets, before), "rejected alias advanced protocol"
        for storage in peers:
            alias = storage.view(torch.float32).reshape(-1)[:3 * groups].view(3, groups)
            try:
                deep_gemm.fp8_all_gather_gemm_nt((lhs[0], alias), weight, output, workspace=ws)
            except ValueError as error:
                assert "alias workspace" in str(error)
            else:
                raise AssertionError("workspace scale alias was accepted")
            assert torch.equal(tickets, before), "rejected scale alias advanced protocol"
        storage = torch.empty(max(3 * k, m * n * 2), device="cuda", dtype=torch.uint8)
        alias_input = storage[:3 * k].view(torch.float8_e4m3fn).view(3, k)
        alias_output = storage[:m * n * 2].view(torch.bfloat16).view(m, n)
        try:
            deep_gemm.fp8_all_gather_gemm_nt((alias_input, lhs[1]), weight, alias_output, workspace=ws)
        except ValueError as error:
            assert "alias operands" in str(error)
        else:
            raise AssertionError("operand/output alias was accepted")

        # Only rank 1 changes layout after capture. A per-stride communication
        # cache would leave it alone in rendezvous while the others launch.
        allocated = len(ws._storage.handles)
        padded_scales.fill_(float("nan"))
        scales.copy_(lhs[1])
        padded = (lhs[0], scales)
        for operands in (padded if rank == 1 else lhs, lhs, padded):
            output.fill_(float("nan"))
            deep_gemm.fp8_all_gather_gemm_nt(operands, weight, output, workspace=ws)
            torch.cuda.synchronize()
            check_output(output, expected)
            assert len(ws._storage.handles) == allocated
        padded_scales.fill_(float("nan"))
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        check_output(output, expected)
    finally:
        del graph
        torch.cuda.synchronize()
        ws.close()
    try:
        ws.reset_state()
    except RuntimeError as error:
        assert "closed" in str(error)
    else:
        raise AssertionError("closed workspace accepted reset")
    return dict(prequantized_api=True, k=k, chunk_rows=chunk_rows, invalid_outputs=True, reset=True,
                strided_scales=True, cache_reuse=True, compile_only=True, aliases_rejected=True)


def fused(x, weight, output, workspace, **kwargs):
    def reject(*args, **kwargs):
        raise AssertionError("generic BF16 used standalone AllGather or GEMM")
    with ExitStack() as stack:
        for module, name in ((dist, "all_gather_into_tensor"), (torch, "mm"),
                             (deep_gemm._C, "bf16_gemm_nt")):
            stack.enter_context(patch.object(module, name, reject))
        execute(workspace, "bf16", x, weight, output, **kwargs)


def check_generic_reuse(group):
    rank, world = (group.rank(), group.size())
    rows = (1, 3, 17, 65, 129, 257)
    k, n = (7168, 1030)
    kw = dict(device='cuda', dtype=torch.bfloat16)
    gen = torch.Generator(device='cuda').manual_seed(27611 + rank)
    ws = deep_gemm.get_workspace_for_all_gather_gemm(group, max(rows) * world, k)
    buffers, graphs = ([], [])
    try:
        for local in rows:
            offset = int(rank == 1)
            x = torch.empty(local * k + offset, **kw)[offset:].view(local, k)
            x.normal_(generator=gen)
            w = torch.randn(n, k, generator=gen, **kw)
            out = torch.empty(local * world, n, **kw)
            gathered, expected = (torch.empty(local * world, k, **kw), torch.empty_like(out))
            fused(x, w, out, ws)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fused(x, w, out, ws)
            graphs.append(graph)
            buffers.append((x, w, out, gathered, expected))
        allocations = len(ws._storage.handles)
        for step in range(18):
            if step == 9:
                ws.reset_state()
            index = step % len(rows)
            x, w, out, gathered, expected = buffers[index]
            x.normal_(generator=gen)
            if step % 5 == 0:
                x[0].zero_()
                w.normal_(generator=gen)
            dist.all_gather_into_tensor(gathered, x, group=group)
            torch.mm(gathered, w.T, out=expected)
            if step % 2:
                graphs[index].replay()
            else:
                fused(x, w, out, ws)
            torch.cuda.synchronize()
            errors(out, expected, world)
        assert len(ws._storage.handles) == allocations, "a warmed shape allocated new buffers"
    finally:
        graphs.clear()
        ws.close()
    return dict(mixed_graphs=True, reset_state=True, offset_source=True)


def check_bf16_short_k(group, *, compile_only=False):
    from utils import check_bf16_comm_contract

    # These odd numbers of BK64 stages cannot be merged into complete BK128 tiles.
    m, n = 128, 1536
    for k in (320, 448):
        ws = deep_gemm.get_workspace_for_all_gather_gemm(group, m, k)
        try:
            x = torch.ones(m // group.size(), k, device=ws.device, dtype=torch.bfloat16)
            for layout, shape in (("nt", (n, k)), ("nn", (k, n))):
                w = x.new_ones(shape)
                out = x.new_full((m, n), 7)
                if compile_only:
                    compile_and_check(ws, "bf16", x, w, out, layout=layout)
                else:
                    execute(ws, "bf16", x, w, out, layout=layout)
                    assert bool((out == k).all()), (layout, k)
                    if k == 320:
                        op = getattr(deep_gemm, f"bf16_all_gather_gemm_{layout}")
                        check_bf16_comm_contract(op, x, w, ws, out)
        finally:
            ws.close()
    return dict(short_k=True, compile_only=compile_only)


def check_bf16_nn(group, *, compile_only=False):
    tp, rank = group.size(), group.rank()
    sms = deep_gemm.get_num_sms()
    if (sms == 39 and torch.cuda.get_device_name() == "ZW-M890P" and os.getenv("DG_BF16_ADAPTIVE") != "0"
            and deep_gemm._C._GemmAGContext.has_copy_engine()):
        if tp == 8:
            # A native grid can already fill one wave with tiles spanning two ranks.
            # The copy still covers one shard, and a replacement tile must fit that shard.
            m, n = 1024, 1024
            plan = inspect_config("bf16_nn", m, n, 4096, tp)
            cus, bm, bn, *_ = plan["selected"][0]
            assert plan["route"] == "ce" and plan["chunk_rows"] == m // tp, plan
            if plan["selected"] != plan["native_selected"]:
                assert (m // tp) % bm == 0, plan
            assert 16 < math.ceil(m / bm) * math.ceil(n / bn) <= cus, plan
        if tp == 4:
            # Fill a third row of blocks without adding a second wave.
            plan = inspect_config("bf16_nn", 256, 1280, 5120, tp)
            assert plan["route"] == "resident", plan
            bm, bn, *_ = plan["resident"]
            assert 20 < math.ceil(256 / bm) * math.ceil(1280 / bn) <= sms, plan
        if tp == 2:
            # More blocks with the same input traffic per block slow the long K loop.
            plan = inspect_config("bf16_nn", 768, 1536, 16384, tp)
            _, bm, bn, *_ = plan["selected"][0]
            assert math.ceil(768 / bm) * math.ceil(1536 / bn) <= 32, plan
    if tp == 8 and sms == 39:
        m, n = 4096, 768
        plan = inspect_config("bf16_nn", m, n, 5120, tp)
        if plan["route"] == "ce":
            # Multiple streams can feed the first panel. Reduce work on the busiest CU too.
            def max_cu_work(tile):
                _, bm, bn, *_ = tile
                tiles = math.ceil(m / bm) * math.ceil(n / bn)
                return math.ceil(tiles / sms) * bm * bn

            selected = plan["selected"][0]
            assert 0 < plan["chunk_rows"] < selected[1], plan
            assert max_cu_work(selected) < max_cu_work(plan["native_selected"][0]), plan
    if tp == 2 and sms == 39:
        # Whole owner tiles let the local projection start before remote data arrives.
        plan = inspect_config("bf16_nn", 8192, 1024, 2048, tp)
        assert (8192 // tp) % plan["native_selected"][0][1] == 0, plan
        if plan["route"] == "ce":
            assert (8192 // tp) % plan["selected"][0][1] == 0, plan
    # K-major inputs need complete K planes. NN also needs complete N planes.
    for layout, bn, bk in (("bf16_nn", 96, 64), ("bf16", 64, 96), ("bf16_nn", 64, 96)):
        tile = (sms, 64, bn, bk, 32, 32, 2, (0, 0, 0))
        try:
            inspect_config(layout, 64, 256, 192, tp, tile)
        except RuntimeError as error:
            assert "operand layout" in str(error)
        else:
            raise AssertionError((layout, tile))
    k = 192
    ws = deep_gemm.get_workspace_for_all_gather_gemm(group, 257 * tp, k)
    rng = torch.Generator(device=ws.device).manual_seed(4201 + rank)
    graph = None
    try:
        for rows, n in ((4, 128), (257, 258)):
            x = torch.randn(rows, k, device=ws.device, dtype=torch.bfloat16, generator=rng)
            w = torch.randn(k, n, device=ws.device, dtype=torch.bfloat16, generator=rng)
            out = x.new_empty((rows * tp, n))
            if compile_only:
                out.fill_(7)
                compile_and_check(ws, "bf16", x, w.T.contiguous(), out)
                compile_and_check(ws, "bf16", x, w, out, layout="nn")
                continue
            full = x.new_empty((rows * tp, k))
            dist.all_gather_into_tensor(full, x, group=group)
            deep_gemm.bf16_all_gather_gemm_nt(x, w.T.contiguous(), out, workspace=ws)
            out.fill_(float("nan"))
            assert deep_gemm.bf16_all_gather_gemm_nn(x, w, out, workspace=ws) is None
            expected = full @ w
            check_output(out, expected)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                deep_gemm.bf16_all_gather_gemm_nn(x, w, out, workspace=ws)
            x.neg_()
            graph.replay()
            check_output(out, -expected)
            graph = None
        return dict(layout="nn", mixed_layout_workspace=True, compile_only=compile_only)
    finally:
        graph = None
        ws.close()


def check_capacity(group, mode, k=512):
    """Warm different grids, replay older Graphs and count actual symmetric allocations."""
    tp, rank = group.size(), group.rank()
    bf16 = mode == "bf16"
    if bf16:
        shapes = [(512, n) for n in (6272, 6400, 6528)]
    elif k == 4096:
        # Exercise both sides of a scale line with noncontiguous scales,
        # including CTAs that span several owners and a second rank layout.
        shapes = [(tp * rows, 2048) for rows in (64, 65, 125, 129)]
    else:
        # Rank packets and row packets share this workspace.
        shapes = [(tp * 3, 144), (tp * 65, 256), (tp * 128, 512), (tp * 3, 512), (tp * 256, 4096)]
        if mode == "blockwise":
            shapes.extend([(tp * 257, 512), (tp * 512, 4096)])
    ws = deep_gemm.get_workspace_for_all_gather_gemm(group, max(m for m, _ in shapes), k, mode=mode)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    saved = []
    graph = None
    try:
        for m, n in shapes:
            rng = torch.Generator(device=ws.device).manual_seed(4201 + m + n)
            raw = torch.randn(m, k, device=ws.device, dtype=torch.bfloat16, generator=rng)
            x = raw.chunk(tp)[rank]
            if not bf16:
                x = tuple(t.chunk(tp)[rank].contiguous() for t in quantize_activation(raw, mode))
                if rank == 1:
                    # Replay must honor both scale strides on this rank, even
                    # when the other ranks use contiguous scales.
                    padded = torch.full((m // tp, 2 * x[1].size(1) + 1), float("nan"), device=ws.device)
                    x = x[0], padded[:, 1::2].copy_(x[1])
            weight = make_weight(n, k, mode, rng)
            out = torch.empty((m, n), device=ws.device, dtype=torch.bfloat16)
            if bf16 and not saved:
                assert not ws._storage.handles
            execute(ws, mode, x, weight, out)
            if bf16 and not saved and deep_gemm.get_num_sms() == 39 and ws._storage.ce_available:
                # A resident plan needs only its own state. Add a copy plan
                # before capturing the original plan in the same workspace.
                assert len(ws._storage.handles) == 1
                tile = inspect_config(mode, m, n, k, tp)["native_selected"][0]
                execute(ws, mode, x, weight, out, configs=tile)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                execute(ws, mode, x, weight, out)
            saved.append((graph, raw, x, weight, out))
        allocated = len(ws._storage.handles)
        if not bf16 and ws._storage.ce_available:
            plans = [inspect_config(mode, m, n, k, tp, quantize=False) for m, n in shapes]
            families = [p.get("family", "native") for p in plans]
            layouts = {p.get("_rank_packet", False) for p in plans if p.get("family") == "packet"}
            # Native codes and scales share two allocations. Each packet layout
            # shares one, whereas peer grids have independent double buffers.
            assert allocated == 2 * ("native" in families) + len(layouts) + families.count("peer")
            if k == 512 and mode == "channelwise" and deep_gemm.get_num_sms() > tp:
                assert all(family == "packet" for family in families)
                if deep_gemm.get_num_sms() == 39:
                    assert len(layouts) == 2
        elif bf16 and deep_gemm.get_num_sms() == 39:
            # The resident grid shares one allocation. Only the explicit CE plan adds a second.
            expected_allocations = 2 if ws._storage.ce_available else 1
            assert allocated == expected_allocations, "compatible plans should share symmetric allocations"
        for step in range(3):
            if step == 1:
                ws.reset_state()
            for graph, raw, x, weight, out in reversed(saved):
                # Change both the FP8 codes and the scales on each replay.
                raw.neg_().mul_(0.5)
                if not bf16:
                    full = quantize_activation(raw, mode)
                    for local, all_rows in zip(x, full):
                        local.copy_(all_rows.chunk(tp)[rank])
                expected = torch.empty_like(out)
                if bf16:
                    torch.mm(raw, weight.T, out=expected)
                else:
                    deep_gemm.fp8_gemm_nt(full, weight, expected)
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                check_output(out, expected)
        assert len(ws._storage.handles) == allocated
        return dict(capacity_buckets=shapes, peak_bytes=torch.cuda.max_memory_allocated() - start,
                    symmetric_allocations=len(ws._storage.handles))
    finally:
        graph = None
        saved.clear()
        ws.close()


def check_epoch_wrap(group):
    rank, world = group.rank(), group.size()
    m, n, k = world * 129, 1280, 4096
    generator = torch.Generator(device="cuda").manual_seed(17011 + rank)
    options = dict(device="cuda", dtype=torch.bfloat16)
    source = torch.randn(129, k, generator=generator, **options)
    weight = torch.randn(n, k, generator=generator, **options)
    output = torch.empty(m, n, **options)
    gathered = torch.empty(m, k, **options)
    workspace = deep_gemm.get_workspace_for_all_gather_gemm(group, m, k)
    graph, records = None, []
    try:
        # Explicit geometry keeps this test on the CE epoch protocol even
        # when automatic resource planning prefers a resident consumer.
        configs = inspect_config("bf16", m, n, k, world)["selected"][0]
        explicit = inspect_config("bf16", m, n, k, world, configs)
        assert explicit["route"] == "ce" and explicit["resident"] is None
        assert explicit["selected"][0][:7] == configs[:7]
        fused(source, weight, output, workspace, configs=configs)
        assert len(workspace._storage.carriers) == 1
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused(source, weight, output, workspace, configs=configs)
        for base in (2**31 - 2, 2**32 - 2):
            torch.cuda.synchronize()
            dist.barrier()
            # Preserve the reader/grid metadata in the other epoch slots.
            workspace._storage.carriers[0]._epochs[:1].fill_(base)
            wire = (base + 2**31) % 2**32 - 2**31
            workspace._storage.carriers[0]._flags.fill_(wire)
            torch.cuda.synchronize()
            dist.barrier()
            for step in range(4):
                source.normal_(generator=generator)
                if step == 2:
                    source[0].zero_()
                    weight.normal_(generator=generator)
                dist.all_gather_into_tensor(gathered, source, group=group)
                expected = gathered @ weight.T
                output.fill_(float("nan"))
                torch.cuda.synchronize()
                dist.barrier()
                if rank == step % world:
                    time.sleep(0.003)
                graph.replay()
                torch.cuda.synchronize()
                errors(output, expected, world)
                records.append(dict(base=base, step=step))
        return dict(tp=world, m=m, n=n, k=k, epoch_wrap=records,
                    rank_skew=True, changed_weights=True, retained_graph=True)
    finally:
        del graph
        workspace.close()


def check_cold_capture(group):
    rank = group.rank()
    k, n = (512, 12288)
    workspace = deep_gemm.get_workspace_for_all_gather_gemm(group, 512, k)
    assert inspect_config("bf16", 512, n, k, group.size())["route"] in ('ce', 'resident')
    x = torch.empty(256, k, device='cuda', dtype=torch.bfloat16)
    w = torch.empty(n, k, device='cuda', dtype=torch.bfloat16)
    out = torch.full((512, n), 7, device='cuda', dtype=torch.bfloat16)
    cold = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(cold):
            deep_gemm.bf16_all_gather_gemm_nt(x, w, out, workspace=workspace)
    except RuntimeError as error:
        assert 'warm' in str(error)
    else:
        raise AssertionError('cold capture must reject before a payload collective')
    assert bool((out == 7).all())
    deep_gemm._C.set_compile_mode(1)
    try:
        deep_gemm.bf16_all_gather_gemm_nt(x, w, out, workspace=workspace)
    finally:
        deep_gemm._C.set_compile_mode(0)
    assert bool((out == 7).all()), 'compile-only changed output'
    records = [dict(cold_capture_rejected=True, compile_only_preserved_output=True)]
    banks = {}
    for m in (128, 256, 512):
        lm = m // 2
        source = torch.randn(lm, k, device='cuda', dtype=torch.bfloat16)
        weight = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
        result = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
        deep_gemm.bf16_all_gather_gemm_nt(source, weight, result, workspace=workspace)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            deep_gemm.bf16_all_gather_gemm_nt(source, weight, result, workspace=workspace)
        banks[m] = (source, weight, result, graph)
    for trial in range(3):
        if trial:
            workspace.reset_state()
        for step, m in enumerate((512, 128, 512, 256, 512)):
            source, weight, result, graph = banks[m]
            generator = torch.Generator(device='cuda').manual_seed(92000 + rank * 1000 + trial * 10 + step)
            source.copy_(torch.randn(source.shape, device='cuda', dtype=torch.bfloat16, generator=generator))
            weight.copy_(torch.randn(weight.shape, device='cuda', dtype=torch.bfloat16, generator=generator))
            gathered = torch.empty(m, k, device='cuda', dtype=torch.bfloat16)
            dist.all_gather_into_tensor(gathered, source, group=group)
            expected = (gathered.float() @ weight.float().T).to(torch.bfloat16)
            graph.replay()
            torch.cuda.synchronize()
            records.append(dict(trial=trial, m=m, route=inspect_config("bf16", m, n, k, group.size())["route"], **errors(result, expected, 2)))
    banks.clear()
    del graph, cold
    torch.cuda.synchronize()
    workspace.close()
    try:
        deep_gemm.bf16_all_gather_gemm_nt(x, w, out, workspace=workspace)
    except RuntimeError as error:
        assert 'closed' in str(error)
    else:
        raise AssertionError('closed workspace was accepted')
    records.append(dict(closed_workspace_rejected=True))
    return dict(cold_capture=True, compile_only=True, mixed_graphs=True, closed=True)


def check_compile_only_release(group):
    """A compile-only plan must not keep its Python workspace alive."""
    m, n, k = 2048, 1024, 128
    ws = workspace(group, "bf16", m, None, k, "ce")
    owner = weakref.ref(ws._storage)
    source = torch.empty((m // group.size(), k), device="cuda", dtype=torch.bfloat16)
    weight = torch.empty((n, k), device=source.device, dtype=source.dtype)
    output = torch.empty((m, n), device=source.device, dtype=source.dtype)
    mode = deep_gemm._C.get_compile_mode()
    deep_gemm._C.set_compile_mode(1)
    try:
        deep_gemm.bf16_all_gather_gemm_nt(source, weight, output, workspace=ws)
    finally:
        deep_gemm._C.set_compile_mode(mode)
    torch.cuda.synchronize()
    dist.barrier()
    # No communication was launched, so disposal needs no collective close.
    del ws
    gc.collect()
    assert owner() is None, "compile-only native plan retains its workspace"
    return dict(compile_only_workspace_released=True)


def check_ce_rejection_reuse(group):
    world, k, n = group.size(), 512, 128
    rows, m = 4, world * 4
    ws = workspace(group, "bf16", m, None, k, "ce")
    x = torch.randn(rows, k, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
    output = torch.full((m, n), 7, device='cuda', dtype=torch.bfloat16)
    graph = None
    try:
        assert not ws._storage.carriers
        valid = (deep_gemm.get_num_sms(), 32, 64, 64, 16, 32, 2, (0, 0, 0))
        execute(ws, "bf16", x, weight, output, configs=valid, launch=False)
        impl = ws._storage.carriers[0]
        before = impl._epochs.clone()
        invalid = (deep_gemm.get_num_sms(), 256, 256, 64, 16, 16, 2, (0, 0, 0))
        try:
            execute(ws, "bf16", x, weight, output, configs=invalid)
        except RuntimeError as error:
            assert 'thread capacity' in str(error)
        else:
            raise AssertionError('oversized BF16 consumer was accepted')
        torch.cuda.synchronize()
        assert torch.equal(before, impl._epochs), 'rejected BF16 consumer advanced the CE epoch'
        assert bool((output == 7).all()), 'rejected BF16 consumer changed output'
        call = lambda: execute(ws, "bf16", x, weight, output, configs=valid)
        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        x.normal_()
        gathered = torch.empty(m, k, device=x.device, dtype=x.dtype)
        dist.all_gather_into_tensor(gathered, x, group=group)
        expected = gathered @ weight.T
        graph.replay()
        torch.cuda.synchronize()
        check_output(output, expected)
    finally:
        del graph
        torch.cuda.synchronize()
        ws.close()
    return dict(rejected_consumer_preserves_epoch=True, reuse_after_rejection=True, changed_input_graph=True)


def check_bf16(args, group):
    tp = group.size()
    records = [check_compile_only_release(group), check_generic_reuse(group), check_epoch_wrap(group),
               check_ce_rejection_reuse(group)]
    # Fine rank-major columns share one rule between dispatch and launch.
    # Exercise its reader grants, changing weights and unaligned-source path.
    for offset in (0, 1):
        records.append(check_case(group, args, "bf16", (3072, 256, 7168), wrap=True, source_offset=offset))
    records.append(check_case(group, args, "bf16", (1000, 4608 if tp == 2 else 3072, 2048), wrap=True))
    # Exercise a real automatic resident schedule with more N tiles than CUs.
    shape = (512, 12288, 512)
    plan = inspect_config("bf16", *shape, tp)
    if plan["resident"] and shape[1] > deep_gemm.get_num_sms() * plan["resident"][1]:
        assert plan["persistent"], "a multi-wave resident grid requires persistent execution"
    records.append(check_case(group, args, "bf16", shape, wrap=True, source_offset=1))
    # A finer CE grid may use two resident blocks per CU.
    records.append(check_case(group, args, "bf16", (640, 256, 7168), wrap=True))
    # Short K retains CE when a persistent resident grid cannot be admitted.
    records.append(check_case(group, args, "bf16", (2048, 1024, 128), wrap=True))
    # Wide projections expose the cost of padding each one-row owner tail.
    records.append(check_case(group, args, "bf16", (tp * 257, 16384, 7168), wrap=True))
    # Exercise one- and two-row folded tails, including a tail crossing
    # two independently published CE chunks.
    for rank_rows, chunk_rows in ((257, 129), (258, 257)):
        shape = (tp * rank_rows, 16384, 7168)
        tile = (deep_gemm.get_num_sms(), 128, 256, 64, 32, 64, 4, (0, 0, 0))
        records.append(check_case(group, args, "bf16", shape, wrap=True, configs=tile, chunk_rows=chunk_rows))
    # Exercise full-K decode and its split-K scratch across retained epochs.
    for m in (8, 16):
        records.append(check_case(group, args, "bf16", (m, 256, 7168), wrap=True, source_offset=1))
    if tp < 8:
        # Partial 16-row tiles must still index consecutive column counters.
        records.append(check_case(group, args, "bf16", (8 + tp, 256, 512), wrap=True))
    if tp == 4:
        for n in (400, 528):
            records.append(check_case(group, args, "bf16", (12, n, 512), wrap=True))
    if tp == 2:
        records.append(check_cold_capture(group))
        records.append(check_case(group, args, "bf16", (516, 256, 7168), wrap=True, source_offset=1))
    for shape in [(8, {2: 6944, 4: 3472, 8: 1928}[tp], 4096),
                  (512, {2: 6944, 4: 3472, 8: 1928}[tp], 4096),
                  (tp * 65, 4096, 2560), (tp * 257, 1030, 7168)]:
        records.append(check_case(group, args, "bf16", shape))
    records.append(check_case(group, args, "bf16", (256, 6400, 7168), wrap=True))
    # Leave one producer CTA per peer beside the complete math wave.
    columns = (deep_gemm.get_num_sms() - tp) * 64
    if columns > 0:
        records.append(check_case(group, args, "bf16", (256, columns, 4096), wrap=True, source_offset=1))
    records.append(check_case(group, args, "bf16", (tp * 128, 2560, 4096), wrap=True, source_offset=1))
    records.append(check_case(group, args, "bf16", (tp * 256, 2560, 4096), wrap=True, source_offset=1))
    records.append(check_case(group, args, "bf16", (tp * 257, 256, 7168), wrap=True))
    plan = inspect_config("bf16", tp * 257, 256, 7168, tp)
    native = plan["native_selected"]
    if plan["route"] == "ce" and plan["selected"][0][3] == native[0][3]:
        assert plan["selected"][1] == native[1], "CE validation dropped native warp-K partitioning"
    if plan["route"] == "ce" and 257 >= native[0][1] and 257 % native[0][1] == 1:
        assert plan["selected"][0][1] <= native[0][1], "tail folding grew an already foldable native tile"
    assert inspect_config("bf16", tp * 17, 1030, 16384, tp)["route"] == "ce"
    records.append(check_case(group, args, "bf16", (tp * 17, 1030, 16384), wrap=True))
    if tp == 8:
        records.append(check_case(group, args, "bf16", (8192, 1024, 512), wrap=True))
    return records


def check_channelwise_dense(m, n, k):
    generator = torch.Generator(device="cuda").manual_seed(19237 + m)
    x = torch.empty(m, k, device="cuda")
    w = torch.empty(n, k, device="cuda")
    qa = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    qw = torch.empty_like(w, dtype=torch.float8_e4m3fn)
    sa = torch.empty(m, 1, device="cuda")
    sw = torch.empty(n, 1, device="cuda")
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    graph = None
    worst = 0.0
    for step in range(3):
        x.normal_(generator=generator)
        w.normal_(generator=generator)
        if step == 2:
            x[0].zero_()
            w[0].zero_()
        a, scale_a, deq_a = quantize_channelwise_reference(x)
        b, scale_b, deq_b = quantize_channelwise_reference(w)
        qa.copy_(a)
        qw.copy_(b)
        sa.copy_(scale_a)
        sw.copy_(scale_b)
        expected = (deq_a @ deq_b.T).bfloat16().float()
        out.fill_(float("nan"))
        if step == 0:
            # Leave tile selection to the public default call.
            deep_gemm.fp8_gemm_nt((qa, sa), (qw, sw), out)
        elif step == 1:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                deep_gemm.fp8_gemm_nt((qa, sa), (qw, sw), out)
            graph.replay()
        else:
            graph.replay()
        actual = out.float()
        assert torch.isfinite(actual).all()
        delta = actual - expected
        relative = float(delta.norm() / expected.norm().clamp_min(1e-12))
        rms = expected.square().mean().sqrt().clamp_min(1e-12)
        scaled = float((delta.abs() / (0.02 * (rms + expected.abs()))).amax())
        assert relative <= 0.005 and scaled <= 1, (m, relative, scaled)
        worst = max(worst, relative)
    # Use exactly representable operands for the independent cancellation check.
    x = torch.ones(32, k, device="cuda")
    w = torch.ones(256, k, device="cuda")
    x[:, ::8] = 1.125
    w[:, k // 2:] = -1
    w[:, -128:] = 1
    qa = x.to(torch.float8_e4m3fn)
    qw = w.to(torch.float8_e4m3fn)
    sa = torch.ones(32, 1, device="cuda")
    sw = torch.ones(256, 1, device="cuda")
    out = torch.empty(32, 256, device="cuda", dtype=torch.bfloat16)
    deep_gemm.fp8_gemm_nt((qa, sa), (qw, sw), out)
    check_output(out, (x @ w.T).bfloat16())
    # Record the original dynamic-scale stress case separately. Long native
    # dot products can lose precision here. check_case checks fused parity.
    qa, sa, da = quantize_channelwise_reference(x)
    qw, sw, dw = quantize_channelwise_reference(w)
    deep_gemm.fp8_gemm_nt((qa, sa), (qw, sw), out)
    expected = (da @ dw.T).bfloat16().float()
    world = dist.get_world_size() if dist.is_initialized() else 2
    plan = inspect_config("channelwise", 32, 256, k, world)
    promote = os.environ.get("DG_FP8_CHANNELWISE_PROMOTION") == "1" and k > 4096
    assert plan.get("_cw_promotion", False) == promote
    if not promote and k == 7168:
        # Native M890P result for this fixture before segmented accumulation
        # (ca9dd63, issue #477). Check every element against the recorded BF16
        # value and report its error against the independent FP32 reference.
        assert torch.equal(out, torch.full_like(out, 258)), "native cancellation result changed"
    else:
        check_output(out, expected)
    cancellation_relative = float((out.float() - expected).norm() / expected.norm())
    return dict(m=m, n=n, k=k, relative=worst, changed_input_graph=True,
                cancellation=True, cancellation_relative=cancellation_relative,
                promotion=promote)


def check_channelwise(args, group):
    tp = group.size()
    enabled = os.environ.get("DG_FP8_CHANNELWISE_PROMOTION") == "1"
    for k in (4096, 4608):
        for quantize in (False, True):
            plan = inspect_config("channelwise", 32, 256, k, tp, quantize=quantize)
            assert plan.get("_cw_promotion", False) == (enabled and k > 4096)
    if tp == 2 and deep_gemm.get_num_sms() == 39 and deep_gemm._C._GemmAGContext.has_copy_engine():
        # A single local panel fits the first wave in both accumulation modes.
        for quantize in (False, True):
            plan = inspect_config("channelwise", 512, 2048, 7168, tp, quantize=quantize)
            assert plan.get("_rank_packet") and plan["_ce_chunk_rows"] == 256, plan
            plan = inspect_config("channelwise", 40, 1792, 5120, tp, quantize=quantize)
            assert plan.get("_cw_ce_warp_k") == 2 and plan["config"][3] == 256, plan
    records = [check_case(group, args, "channelwise", shape, route, wrap=wrap)
               for shape, route, wrap in [
                   ((24, 10240, 3072), "auto", True),
                   ((32, 10240, 3072), "auto", True),
                   ((tp * 2, 2048, 2560), "auto", False),
                   ((tp * 2, 256, 7168), "auto", True),
                   ((tp * 20, 3072, 512), "auto", True),
                   ((tp * 32, 2304, 1536), "auto", True),
                   ((tp * 33, 1536, 2048), "auto", True),
                   ((128, 4608, 8192), "auto", True),
                   ((tp * 7, 1280, 4096), "auto", True),
                   ((128, 1280, 4096), "auto", True),
                   ((tp * 20, 1280, 4096), "auto", True),
                   ((tp * 64, 1280, 1536), "auto", True),
                   ((tp * 80, 3072, 512), "auto", True),
                   ((tp * 384, 4608, 4096), "auto", True),
                   ((tp * 65, 10240, 3072), "auto", False),
                   ((tp * 256, 4096, 4096), "packet", True),
                   ((tp * 257, 4096, 4096), "native", True),
               ]]
    if group.rank() == 0:
        records.append(check_channelwise_dense(80, 24832, 7168))
    dist.barrier()
    if tp == 4:
        for shape in ((1024, 2560, 5120), (520, 6784, 6144)):
            records.append(check_case(group, args, "channelwise", shape))
    records.extend(check_fp8_api(group, "channelwise", k, chunk)
                   for k, chunk in ((128, 0), (256, 0), (256, 2), (512, 0)))
    return records


def check_blockwise_scale_math(group):
    """Check native BK512 and fused scaling against decoded FP32 math."""
    rank, tp = group.rank(), group.size()
    m, n, k = tp * 5, 256, 2560
    generator = torch.Generator(device="cuda").manual_seed(18203)
    raw = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=generator)
    ramp = torch.arange(1, k // 128 + 1, device=raw.device, dtype=torch.float32)
    raw.mul_(ramp.repeat_interleave(128))
    generator.manual_seed(18217 + rank)
    weight = make_weight(n, k, "blockwise", generator)
    weight[1].mul_(ramp)
    codes, scales = quantize_activation(raw, "blockwise")
    decoded = codes.float() * scales.repeat_interleave(128, dim=1)
    decoded_weight = weight[0].float() * weight[1].repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    expected = (decoded @ decoded_weight.T).bfloat16()
    output = torch.full_like(expected, float("nan"))
    config = (deep_gemm.get_num_sms(), 32, 128, 512, 16, 32, 2, (0, 0, 0))
    deep_gemm.fp8_gemm_nt((codes, scales), weight, output, configs=config)
    torch.cuda.synchronize()
    check_output(output, expected)
    ws = deep_gemm.get_workspace_for_all_gather_gemm(group, mode="blockwise", fixed_shape=(m, n, k))
    try:
        source = raw.chunk(tp)[rank].contiguous()
        output.fill_(float("nan"))
        execute(ws, "blockwise", source, weight, output)
        torch.cuda.synchronize()
        check_output(output, expected)
    finally:
        ws.close()
    return dict(independent_float32_reference=True, native_bk512=True, m=m, n=n, k=k)


def check_blockwise(args, group):
    tp = group.size()
    inline = {2: (258, 13568, 6144), 4: (260, 8192, 7168), 8: (264, 6784, 6144)}[tp]
    records = [check_case(group, args, "blockwise", shape, route, wrap=wrap)
               for shape, route, wrap in [
                   ((tp * 20, 2304, 1536), "auto", True),
                   ((tp * 4, 8192, 1536), "auto", True),
                   ((tp * 65, 12288, 512), "auto", True),
                   ((tp * 3, 2048, 2560), "auto", False),
                   ((tp * 257, 256, 7168), "auto", True),
                   ((tp * 384, 4608, 4096), "auto", True),
                   ((tp * 1024, 512, 7168), "rank_tail", True),
                   ((tp * 256, 512, 512), "wide_prefill", False),  # Four N tiles per task.
                   ((tp * 256, 640, 512), "wide_prefill", False),  # One N tile per task.
                   (inline, "auto", True),
                   ((tp * 256, 4096, 4096), "packet", True),
                   ((tp * 257, 4096, 4096), "native", True),
               ]]
    for shape in ((tp * 5, 2304, 1536), (tp * 5, 1280, 2560)):
        records.append(check_case(group, args, "blockwise", shape, wrap=True))
    records.append(check_blockwise_scale_math(group))
    records.extend(check_fp8_api(group, "blockwise", k, chunk)
                   for k, chunk in ((128, 0), (256, 0), (256, 2), (512, 0)))
    return records


def measure(graph, iterations, repeats):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        graph.replay()
    stop.record()
    stop.synchronize()
    sample = torch.tensor(start.elapsed_time(stop) * 1000 / (iterations * repeats), device="cuda")
    dist.all_reduce(sample, op=dist.ReduceOp.MAX)
    return float(sample)


def benchmark_case(group, args, precision, m):
    rank, tp = group.rank(), group.size()
    n, k = args.n, args.k
    assert m > 0 and m % tp == 0
    rng = torch.Generator(device="cuda").manual_seed(98221 + rank)
    x = torch.randn((m // tp, k), device="cuda", dtype=torch.bfloat16, generator=rng)
    weight = make_weight(n, k, precision, rng)
    gathered = torch.empty((m, k), device="cuda", dtype=torch.bfloat16)
    expected = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(expected)
    ws = workspace(group, precision, m, n, k, args.route)
    if precision != "bf16":
        import sgl_kernel

        codes = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
        scales = torch.empty((m, 1 if precision == "channelwise" else k // 128), device="cuda")

    def baseline():
        dist.all_gather_into_tensor(gathered, x, group=group)
        if precision == "bf16":
            torch.mm(gathered, weight.T, out=expected)
        else:
            if precision == "channelwise":
                torch.ops.sgl_kernel.sgl_per_token_quant_fp8(gathered, codes, scales)
            else:
                torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2(
                    gathered, codes, scales, 128, 1e-10, -448.0, 448.0, False, False, None
                )
            deep_gemm.fp8_gemm_nt((codes, scales), weight, expected)

    def optimized():
        execute(ws, precision, x, weight, output)

    captures = min(3, args.samples)
    graphs = {}
    single_calls = []
    graph = None
    try:
        for function in (baseline, optimized):
            for _ in range(3):
                function()
        torch.cuda.synchronize()
        check_output(output, expected)
        # A batch can conceal a stale first result with later correct calls.
        # Check one complete call after changing inputs before measuring batches.
        for function in (baseline, optimized):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                function()
            single_calls.append(graph)
        for _ in range(3):
            x.normal_(generator=rng)
            expected.fill_(float("nan"))
            output.fill_(float("nan"))
            for graph in single_calls:
                graph.replay()
            torch.cuda.synchronize()
            check_output(output, expected)
        single_calls.clear()
        del graph
        for label, function in (("baseline", baseline), ("optimized", optimized)):
            graphs[label] = []
            for _ in range(captures):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(args.repeats):
                        function()
                graphs[label].append(graph)
        # Exclude first-replay initialization from both complete call paths.
        # Keep the same warmup count and timing order for every implementation.
        for graph in (item for collection in graphs.values() for item in collection):
            for _ in range(3):
                graph.replay()
        torch.cuda.synchronize()
        check_output(output, expected)
        # Validate every captured graph with fresh activations and poisoned
        # outputs; rechecking the eager result cannot detect a missing node.
        x.normal_(generator=rng)
        for capture in range(captures):
            expected.fill_(float("nan"))
            output.fill_(float("nan"))
            graphs["baseline"][capture].replay()
            graphs["optimized"][capture].replay()
            torch.cuda.synchronize()
            check_output(output, expected)
        samples = {name: [] for name in graphs}
        for sample in range(args.samples):
            order = ("baseline", "optimized") if sample % 2 == 0 else ("optimized", "baseline")
            for name in order:
                dist.barrier()
                samples[name].append(measure(graphs[name][sample % captures], args.iterations, args.repeats))
        baseline_us, optimized_us = (statistics.median(samples[name]) for name in ("baseline", "optimized"))
        x.normal_(generator=rng)
        expected.fill_(float("nan"))
        output.fill_(float("nan"))
        graphs["baseline"][0].replay()
        graphs["optimized"][0].replay()
        torch.cuda.synchronize()
        check_output(output, expected)
        return dict(precision=precision, tp=tp, m=m, n=n, k=k,
                    baseline_us=baseline_us, optimized_us=optimized_us,
                    speedup=baseline_us / optimized_us, samples_us=samples,
                    iterations=args.iterations, repeats=args.repeats, samples=args.samples, captures=captures, capture_medians_us={name: [statistics.median(samples[name][i::captures]) for i in range(captures)] for name in samples},
                    changed_input_graph=True, workspace=type(ws).__name__,
                    actual_plan=inspect_config("bf16", m, n, k, tp) if precision == "bf16" else None)
    finally:
        single_calls.clear()
        graphs.clear()
        del graph
        torch.cuda.synchronize()
        ws.close()


def compile_case(group, mode, shape, route):
    """Warm a complete AG operation without advancing communication epochs."""
    m, n, k = shape
    ws = workspace(group, mode, m, n, k, route)
    source = torch.empty((m // group.size(), k), device=ws.device, dtype=torch.bfloat16)
    weight = torch.empty((n, k), device=ws.device, dtype=torch.bfloat16)
    if mode != "bf16":
        scales = (n, 1) if mode == "channelwise" else ((n + 127) // 128, k // 128)
        weight = (torch.empty((n, k), device=ws.device, dtype=torch.float8_e4m3fn),
                  torch.empty(scales, device=ws.device, dtype=torch.float32))
    output = torch.full((m, n), 7, device=ws.device, dtype=torch.bfloat16)
    try:
        compile_and_check(ws, mode, source, weight, output)
        return dict(shape=shape, route=route, compile_only=True)
    finally:
        ws.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bf16", "channelwise", "blockwise", "all"), default="all")
    parser.add_argument("--route", choices=("auto", "packet", "native"), default="auto", help="benchmark transport")
    parser.add_argument("--check-large-copy", action="store_true", help="TP2 FP8 Native CE copy beyond 2 GiB per shard")
    parser.add_argument("--check-mismatch", action="store_true", help="bounded TP2 initialization checks")
    parser.add_argument("--compile-only", action="store_true", help="compile distributed smoke or replay cases")
    parser.add_argument("--caselist", type=Path, help="replay recorded AllGatherGemm cases for one TP group")
    parser.add_argument("--smoke", action="store_true", help="representative correctness and Graph regression")
    parser.add_argument("--benchmark", action="store_true", help="compare complete serial and optimized operations")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--ms", type=int, nargs="+", default=[256, 512, 1024, 2048])
    parser.add_argument("--n", type=int)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.caselist and (args.smoke or args.benchmark):
        parser.error("--caselist excludes --smoke and --benchmark")
    if args.compile_only and (args.benchmark or not (args.smoke or args.caselist)):
        parser.error("--compile-only requires --smoke or --caselist and excludes --benchmark")
    if args.steps < 4 or min(args.iterations, args.repeats, args.samples) < 1:
        parser.error("steps must be at least four and timing counts must be positive")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=30 if args.check_mismatch else 600))
    group = dist.group.WORLD
    try:
        tp = group.size()
        if tp not in (2, 4, 8):
            raise ValueError("TP must be 2, 4 or 8")
        precisions = ("bf16", "channelwise", "blockwise") if args.precision == "all" else (args.precision,)
        if args.check_mismatch:
            if tp != 2:
                raise ValueError("--check-mismatch requires TP2")
            finish(args, [check_workspace_mismatch(group)])
        elif args.check_large_copy:
            if tp != 2 or args.precision == "bf16":
                raise ValueError("--check-large-copy requires TP2 and FP8")
            modes = ("channelwise", "blockwise") if args.precision == "all" else (args.precision,)
            finish(args, [check_large_copy(group, mode) for mode in modes])
        elif args.caselist:
            from utils import read_cmds_from_file
            cases = read_cmds_from_file(args.caselist)
            if not cases:
                raise ValueError("empty AllGatherGemm caselist")
            for case in cases:
                replay_case(case, compile_only=args.compile_only)
            finish(args, [dict(m=c["m"], n=c["n"], k=c["k"]) for c in cases])
        elif args.benchmark:
            args.n = args.n if args.n is not None else {2: 6944, 4: 3472, 8: 1928}[tp]
            records = [benchmark_case(group, args, precision, m) for precision in precisions for m in args.ms]
            if group.rank() == 0:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(dict(validation="PASS", results=records,
                    baseline="BF16 PCCL AllGather -> torch.mm; FP8: BF16 PCCL AllGather -> SGLang quant -> default fp8_gemm_nt",
                    timing="median of max-rank complete Graph calls", package=deep_gemm.__file__,
                    device=torch.cuda.get_device_name()), indent=2) + "\n")
        else:
            checks = dict(bf16=check_bf16, channelwise=check_channelwise, blockwise=check_blockwise)
            records = []
            for precision in precisions:
                print("CHECK", precision, flush=True)
                if args.smoke:
                    if precision == "bf16":
                        cases = [((tp * 7, 1280, 4096), "auto"), ((tp * 65, 256, 7168), "auto")]
                    else:
                        cases = [((tp * 2, 256, 7168), "auto"), ((tp * 65, 10240, 3072), "auto"),
                                 ((tp * 256, 4096, 4096), "packet"), ((tp * 257, 4096, 4096), "native")]
                    if args.compile_only:
                        results = [compile_case(group, precision, shape, route) for shape, route in cases]
                        if precision == "bf16":
                            results.append(check_bf16_short_k(group, compile_only=True))
                            results.append(check_bf16_nn(group, compile_only=True))
                        records.append(dict(precision=precision, checks=results))
                        continue
                    results = [check_case(group, args, precision, shape, route, wrap=True)
                               for shape, route in cases]
                    if precision != "bf16":
                        results.append(check_fp8_api(group, precision))
                    else:
                        results.append(check_compile_only_release(group))
                else:
                    results = checks[precision](args, group)
                if precision == "bf16":
                    results.append(check_bf16_short_k(group))
                    results.append(check_bf16_nn(group))
                results.append(check_capacity(group, precision))
                if precision != "bf16" and not args.smoke:
                    results.append(check_capacity(group, precision, k=4096))
                records.append(dict(precision=precision, checks=results))
            finish(args, records)
    except Exception:
        # Report the failing rank even if a peer is still blocked in a collective.
        import traceback
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
