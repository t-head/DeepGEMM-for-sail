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
import time
from unittest.mock import patch
import weakref

import torch
import torch.distributed as dist
import torch.nn.functional as F
import deep_gemm



def quantize_activation(source, mode):
    import sgl_kernel

    m, k = source.shape
    codes = torch.empty_like(source, dtype=torch.float8_e4m3fn)
    scales = torch.empty((m, 1 if mode == "channelwise" else k // 128), device=source.device)
    if mode == "channelwise":
        torch.ops.sgl_kernel.sgl_per_token_quant_fp8(source, codes, scales)
    else:
        torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2(
            source, codes, scales, 128, 1e-10, -448.0, 448.0, False, False, None
        )
    return codes, scales


def make_weight(n, k, mode, generator):
    source = torch.randn((n, k), generator=generator, device="hggc", dtype=torch.bfloat16)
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



def workspace(group, mode, m, n, k, route="auto"):
    if mode == "bf16":
        return deep_gemm.get_workspace_for_all_gather_gemm(group, m, k)
    from deep_gemm.gemm_comm import (
        _NativeFp8GemmAGWorkspace,
        _PacketFp8GemmAGWorkspace,
    )

    if route == "native":
        return _NativeFp8GemmAGWorkspace(
            group, m, n, k, mode=mode, chunk_rows=min(m // group.size(), 128),
            _bulk_scale_push=mode == "blockwise",
        )
    if route == "rank_tail":
        # A complete owner packet keeps BM192 and predicates its final M tile.
        config = deep_gemm._C._gemm_comm_fp8_blockwise_gemm_ag_config(
            m, n, k, group.size(),
            (deep_gemm.get_num_sms(), 192, 256, 128, 48, 64, 4, (0, 0, 0)),
        )["config"]
        return _PacketFp8GemmAGWorkspace(
            group, m, n, k, mode=mode, config=config,
            _ce_chunk_rows=m // group.size(), _rank_packet=True,
        )
    if route == "packet":
        return _PacketFp8GemmAGWorkspace(
            group, m, n, k, mode=mode, _ce_chunk_rows=m // group.size(), _rank_packet=True,
        )
    return deep_gemm.get_workspace_for_all_gather_gemm(group, m, k, mode=mode, n=n)


def implementation(workspace):
    """Protocol diagnostics explicitly unwrap the public workspace."""
    return getattr(workspace, "_impl", workspace)


def execute(ws, mode, x, weight, output):
    if mode == "bf16":
        result = deep_gemm.bf16_all_gather_gemm_nt(x, weight, output, workspace=ws)
    else:
        result = deep_gemm.fp8_all_gather_gemm_nt(x, weight, output, workspace=ws)
    assert result is None, "public GEMM communication operations return None"


def reference(raw, weight, output, mode):
    if mode == "bf16":
        torch.mm(raw, weight.T, out=output)
    else:
        deep_gemm.fp8_gemm_nt(quantize_activation(raw, mode), weight, output)


def seed_epoch(ws, mode, x, weight, output, previous):
    """Seed the retained producer protocol, including its reader grants."""
    signed = (previous + 2**31) % 2**32 - 2**31
    ws = getattr(ws, "_impl", ws)
    kind = type(ws).__name__
    if mode == "bf16":
        m, n, k = output.size(0), output.size(1), x.size(1)
        plan = ws._heuristic_plan(m, n, k)
        if plan["route"] == "resident":
            tile = tuple(plan["resident"])
            carrier = ws._resident_serial[(m, n, tile)]
            operation = ws._operation(x, weight, output, plan["selected"], plan["chunk_rows"], plan)
            attrs = deep_gemm._C._gemm_comm_bf16_gemm_ag(x, weight, output, operation, False)
            carrier._epochs.fill_(previous)
            carrier._flags.fill_(signed)
            counter = ws.world * carrier._capacity * 16
            if plan["block_k"] == 16:
                # Tiny split-K reuses this line for per-column completions.
                # Completed calls leave even counters, independently of the
                # copy-actor count and the communication epoch's high word.
                carrier._flags.view(torch.int64)[counter:counter + 16].zero_()
            else:
                carrier._flags.view(torch.int64)[counter] = previous * tile[-1]
            return lambda calls: bool(torch.all(carrier._epochs[:attrs[2]] == previous + calls))
        carriers = ((ws,) if plan["route"] == "ce" else
                    ws._weight_exchange[n].workspaces if plan["route"] == "weight_exchange" else ())
        for carrier in carriers:
            carrier._epochs[:1].fill_(previous)
            carrier._flags.fill_(signed)
        if carriers:
            return lambda calls: all(int(carrier._epochs[0]) == previous + calls for carrier in carriers)
        return None
    if kind == "_InlineFp8GemmAGWorkspace":
        from deep_gemm.gemm_comm import _fp8_ag_execute
        attrs = _fp8_ag_execute(ws.channelwise, (x, ws.scale_template), weight, output,
                                ws._native, launch=False)
        warps = (ws.config[1] // ws.config[4]) * (ws.config[2] // ws.config[5])
        useful = (x.size(0) * (x.size(1) // 512) + warps - 1) // warps
        producers = 1 if ws.producer == "peer" else min(ws.actors, attrs[2], useful)
        ws.plan["tickets"].fill_(previous)
        ws.counts.zero_()
        if producers > 1:
            ws.counts[0] = previous * producers
        ws.plan["buffer"][2 * ws.plan["phase"]:].view(torch.int32).fill_(signed)
        return lambda calls: bool(torch.all(ws.plan["tickets"][:attrs[2]] == previous + calls))
    if kind == "_PacketFp8GemmAGWorkspace":
        carrier = ws.copy_engine
        carrier._epochs.fill_(previous)
        carrier._flags.fill_(signed)
        offset = ws.world * carrier._capacity * 16
        carrier._flags.view(torch.int64)[offset:offset + 16].zero_()
        return lambda calls: int(carrier._epochs[0]) % 2**32 == (previous + calls) % 2**32
    if kind == "_NativeFp8GemmAGWorkspace":
        carrier, stage = ws.carrier, ws.plan["stage_tickets"]
        carrier._epochs[:1].fill_(previous)
        carrier._flags.fill_(signed)
        stage[:-1].fill_(previous)
        stage[-1:].view(torch.int32)[0] = signed
        return lambda calls: int(carrier._epochs[0]) == previous + calls
    return None


def check_case(group, args, mode, shape, route="auto", *, wrap=False, imbalance=False, source_offset=0):
    m, n, k = shape
    rank, world = group.rank(), group.size()
    if imbalance and rank == 0:
        n *= 2
    rows = m // world
    generator = torch.Generator(device="hggc")
    weights = torch.Generator(device="hggc").manual_seed(937721 + rank * 37 + k)
    weight = make_weight(n, k, mode, weights)
    ws = workspace(group, mode, m, n, k, route)
    raw = torch.empty((m, k), device="hggc", dtype=torch.bfloat16)
    # Exercise the 512-byte BF16 vector path; generic reuse checks misalignment.
    prefix = 32
    source_guard = torch.full((rows * k + 512,), 11, device="hggc", dtype=torch.bfloat16)
    if mode == "bf16":
        size = source_guard.element_size()
        prefix += (-(source_guard.data_ptr() + prefix * size) % 512) // size
    prefix += source_offset
    x = source_guard.narrow(0, prefix, rows * k).view(rows, k)
    output_guard = torch.full((m * n + 64,), 13, device="hggc", dtype=torch.bfloat16)
    output = output_guard[32:-32].view(m, n)
    expected = torch.empty_like(output)

    def reject(*unused, **kwargs):
        raise AssertionError("optimized call used a standalone payload collective")

    def fused():
        with ExitStack() as stack:
            for name in ("all_gather", "all_gather_into_tensor"):
                stack.enter_context(patch.object(dist, name, reject))
            execute(ws, mode, x, weight, output)

    generator.manual_seed(939001 + k)
    raw.normal_(generator=generator)
    x.copy_(raw[rank * rows:(rank + 1) * rows])
    reference(raw, weight, expected, mode)
    # Lazy collective workspace setup belongs outside the payload guard.
    execute(ws, mode, x, weight, output)
    fused()
    torch.hggc.synchronize()
    check_output(output, expected)
    if world == 8 and mode != "bf16":
        impl = implementation(ws)
        carrier = getattr(impl, "copy_engine", getattr(impl, "carrier", None))
        if carrier is not None:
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
        try:
            deep_gemm.fp8_all_gather_gemm_nt(x, weight, output, workspace=ws, configs=config)
        except ValueError as error:
            assert "automatic configs" in str(error)
        else:
            raise AssertionError("BF16-input FP8 accepted unsupported explicit configs")
        query = getattr(deep_gemm._C, f'_gemm_comm_fp8_{mode}_gemm_ag_config')
        try:
            query(m, n, k, world, config, quantize=True)
        except RuntimeError as error:
            assert "automatic configs" in str(error)
        else:
            raise AssertionError("quantizing config query silently ignored explicit configs")
        impl = implementation(ws)
        if type(impl).__name__ == '_PacketFp8GemmAGWorkspace':
            bad_storage = torch.empty(x.numel() + 1, device=x.device, dtype=x.dtype)
            bad_input = bad_storage[1:].view_as(x)
            before = impl.copy_engine._epochs.clone()
            try:
                execute(ws, mode, bad_input, weight, output)
            except RuntimeError as error:
                assert "alignment" in str(error)
            else:
                raise AssertionError("misaligned BF16 packet input was accepted")
            torch.hggc.synchronize()
            assert torch.equal(impl.copy_engine._epochs, before), "rejected packet input advanced its epoch"
        native = implementation(ws)._native
        torch.hggc.set_device((x.device.index + 1) % world)
        try:
            try:
                ws.close()
            except RuntimeError as error:
                assert "device" in str(error)
            else:
                raise AssertionError("close accepted the wrong current device")
        finally:
            torch.hggc.set_device(x.device.index)
        assert implementation(ws)._native is native, "rejected close discarded the native operation"
        # A rejected call must leave the next collective invocation usable.
        fused()
        torch.hggc.synchronize()
        check_output(output, expected)
    if mode == "channelwise" and k > 4096:
        # A cancelling dot exposes lost long-K accumulator promotion that
        # ordinary random operands can hide inside relative-error tolerance.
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
        torch.hggc.synchronize()
        check_output(output, expected)
    graphs = []
    graph = None
    try:
        for count in (1, 2):
            graph = torch.hggc.CUDAGraph()
            with torch.hggc.graph(graph):
                for _ in range(count):
                    fused()
            graphs.append(graph)
        for start in ((1, 2**31 - 3, 2**32 - 3) if wrap else (None,)):
            check_epoch = None if start is None else seed_epoch(ws, mode, x, weight, output, start - 1)
            if start is not None:
                assert check_epoch is not None, (type(ws).__name__, mode, shape)
            torch.hggc.synchronize()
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
                torch.hggc.synchronize()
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
        torch.hggc.synchronize()
        reference(raw, weight, expected, mode)
        check_output(output, expected)
    finally:
        graphs.clear()
        del graph
        torch.hggc.synchronize()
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
            deep_gemm._C._gemm_comm_fp8_channelwise_gemm_ag_config(32, 10240, 3072, tp, invalid)
        except RuntimeError as error:
            assert "scale copy" in str(error), str(error)
        else:
            raise AssertionError("accepted a tile with an indivisible scale-copy layout")
    m, n = tp * 3, 144
    rng = torch.Generator(device="hggc").manual_seed(19333)
    raw = torch.randn(m, k, device="hggc", dtype=torch.bfloat16, generator=rng)
    weights = torch.Generator(device="hggc").manual_seed(19711 + rank)
    weight = make_weight(n, k, mode, weights)
    full = quantize_activation(raw, mode)
    lhs = (full[0][rank * 3:(rank + 1) * 3].contiguous(),
           full[1][rank * 3:(rank + 1) * 3].contiguous())
    groups = full[1].size(1)
    padded_scales = torch.empty((3, groups * 2 + 3), device="hggc")
    scales = padded_scales[:, 1:1 + groups * 2:2]
    scales.copy_(lhs[1])
    lhs = (lhs[0], scales)
    output = torch.full((m, n), 7, device="hggc", dtype=torch.bfloat16)
    expected = torch.empty_like(output)
    deep_gemm.fp8_gemm_nt(full, weight, expected)
    from deep_gemm.gemm_comm import _get_workspace_for_fp8_all_gather_gemm
    ws = (_get_workspace_for_fp8_all_gather_gemm(
        group, m, k, mode, backend="fused", chunk_rows=chunk_rows)
        if chunk_rows else deep_gemm.get_workspace_for_all_gather_gemm(
            group, m, k, mode=mode, quantize=False))
    graph = None
    try:
        deep_gemm._C.set_compile_mode(1)
        try:
            deep_gemm.fp8_all_gather_gemm_nt(lhs, weight, output, workspace=ws)
        finally:
            deep_gemm._C.set_compile_mode(0)
        torch.hggc.synchronize()
        assert bool((output == 7).all()), "compile-only changed output"
        assert deep_gemm.fp8_all_gather_gemm_nt(lhs, weight, output, workspace=ws) is None
        torch.hggc.synchronize()
        check_output(output, expected)
        for invalid in (output.float(), output[:-1], output.T):
            try:
                deep_gemm.fp8_all_gather_gemm_nt(lhs, weight, invalid, workspace=ws)
            except (ValueError, RuntimeError):
                pass
            else:
                raise AssertionError("invalid FP8 output was accepted")
        graph = torch.hggc.CUDAGraph()
        with torch.hggc.graph(graph):
            deep_gemm.fp8_all_gather_gemm_nt(lhs, weight, output, workspace=ws)
        ws.reset_state()
        raw.normal_(generator=rng)
        full = quantize_activation(raw, mode)
        lhs[0].copy_(full[0][rank * 3:(rank + 1) * 3])
        lhs[1].copy_(full[1][rank * 3:(rank + 1) * 3])
        deep_gemm.fp8_gemm_nt(full, weight, expected)
        output.fill_(float("nan"))
        graph.replay()
        torch.hggc.synchronize()
        check_output(output, expected)
        plan = implementation(ws)._plan(m, n, lhs[1], None)
        before = plan["tickets"].clone()
        if "carrier" in plan:
            bad_storage = torch.empty(lhs[0].numel() + 1, device=lhs[0].device, dtype=lhs[0].dtype)
            bad_codes = bad_storage[1:].view_as(lhs[0])
            try:
                deep_gemm.fp8_all_gather_gemm_nt((bad_codes, lhs[1]), weight, output, workspace=ws)
            except RuntimeError:
                pass
            else:
                raise AssertionError("odd-byte FP8 CE activation offset was accepted")
            torch.hggc.synchronize()
            assert torch.equal(plan["tickets"], before), "rejected FP8 CE view advanced protocol"
            deep_gemm.fp8_all_gather_gemm_nt(lhs, weight, output, workspace=ws)
            torch.hggc.synchronize()
            check_output(output, expected)
            before = plan["tickets"].clone()
        peers = plan.get("views", ())
        payloads = plan["carrier"]._views if "carrier" in plan else (plan["buffer"], *peers)
        for storage in payloads:
            alias = storage.view(torch.uint8).reshape(-1)[:3 * k].view(torch.float8_e4m3fn).view(3, k)
            for _ in range(2):
                try:
                    deep_gemm.fp8_all_gather_gemm_nt((alias, lhs[1]), weight, output, workspace=ws)
                except ValueError as error:
                    assert "alias workspace" in str(error)
                else:
                    raise AssertionError("workspace alias was accepted")
                assert torch.equal(plan["tickets"], before), "rejected alias advanced protocol"
        for storage in (plan["buffer"], *peers):
            alias = storage.view(torch.float32).reshape(-1)[:3 * groups].view(3, groups)
            try:
                deep_gemm.fp8_all_gather_gemm_nt((lhs[0], alias), weight, output, workspace=ws)
            except ValueError as error:
                assert "alias workspace" in str(error)
            else:
                raise AssertionError("workspace scale alias was accepted")
            assert torch.equal(plan["tickets"], before), "rejected scale alias advanced protocol"
        storage = torch.empty(max(3 * k, m * n * 2), device="hggc", dtype=torch.uint8)
        alias_input = storage[:3 * k].view(torch.float8_e4m3fn).view(3, k)
        alias_output = storage[:m * n * 2].view(torch.bfloat16).view(m, n)
        try:
            deep_gemm.fp8_all_gather_gemm_nt((alias_input, lhs[1]), weight, alias_output, workspace=ws)
        except ValueError as error:
            assert "alias operands" in str(error)
        else:
            raise AssertionError("operand/output alias was accepted")
    finally:
        del graph
        torch.hggc.synchronize()
        ws.close()
    try:
        ws.reset_state()
    except RuntimeError as error:
        assert "closed" in str(error)
    else:
        raise AssertionError("closed workspace accepted reset")
    return dict(prequantized_api=True, k=k, chunk_rows=chunk_rows, invalid_outputs=True, reset=True,
                strided_scales=True, compile_only=True, aliases_rejected=True)


def fused(x, weight, output, workspace, **kwargs):
    def reject(*args, **kwargs):
        raise AssertionError("generic BF16 used standalone AllGather or GEMM")
    with ExitStack() as stack:
        for module, name in ((dist, "all_gather_into_tensor"), (torch, "mm"),
                             (deep_gemm._C, "bf16_gemm_nt")):
            stack.enter_context(patch.object(module, name, reject))
        deep_gemm.bf16_all_gather_gemm_nt(x, weight, output, workspace=workspace, **kwargs)


def check_generic_reuse(group):
    rank, world = (group.rank(), group.size())
    rows = (1, 3, 17, 65, 129, 257)
    k, n = (7168, 1030)
    kw = dict(device='hggc', dtype=torch.bfloat16)
    gen = torch.Generator(device='hggc').manual_seed(27611 + rank)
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
            graph = torch.hggc.CUDAGraph()
            with torch.hggc.graph(graph):
                fused(x, w, out, ws)
            graphs.append(graph)
            buffers.append((x, w, out, gathered, expected))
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
            torch.hggc.synchronize()
            errors(out, expected, world)
    finally:
        graphs.clear()
        ws.close()
    return dict(mixed_graphs=True, reset_state=True, offset_source=True)


def check_epoch_wrap(group):
    rank, world = group.rank(), group.size()
    m, n, k = world * 129, 1280, 4096
    generator = torch.Generator(device="hggc").manual_seed(17011 + rank)
    options = dict(device="hggc", dtype=torch.bfloat16)
    source = torch.randn(129, k, generator=generator, **options)
    weight = torch.randn(n, k, generator=generator, **options)
    output = torch.empty(m, n, **options)
    gathered = torch.empty(m, k, **options)
    workspace = deep_gemm.get_workspace_for_all_gather_gemm(group, m, k)
    graph, records = None, []
    try:
        # Explicit geometry keeps this test on the CE epoch protocol even
        # when automatic resource planning prefers a resident consumer.
        configs = deep_gemm._C._gemm_comm_bf16_gemm_ag_config(m, n, k, world)["selected"][0]
        fused(source, weight, output, workspace, configs=configs)
        assert implementation(workspace)._native_transport is not None
        graph = torch.hggc.CUDAGraph()
        with torch.hggc.graph(graph):
            fused(source, weight, output, workspace, configs=configs)
        for base in (2**31 - 2, 2**32 - 2):
            torch.hggc.synchronize()
            dist.barrier()
            # Preserve the reader/grid metadata in the other epoch slots.
            implementation(workspace)._epochs[:1].fill_(base)
            wire = (base + 2**31) % 2**32 - 2**31
            implementation(workspace)._flags.fill_(wire)
            torch.hggc.synchronize()
            dist.barrier()
            for step in range(4):
                source.normal_(generator=generator)
                if step == 2:
                    source[0].zero_()
                    weight.normal_(generator=generator)
                dist.all_gather_into_tensor(gathered, source, group=group)
                expected = gathered @ weight.T
                output.fill_(float("nan"))
                torch.hggc.synchronize()
                dist.barrier()
                if rank == step % world:
                    time.sleep(0.003)
                graph.replay()
                torch.hggc.synchronize()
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
    workspace = deep_gemm.get_workspace_for_all_gather_gemm(group, 512, k, 'auto')
    assert implementation(workspace).selected_backend(512, n, k) in ('ce', 'resident')
    x = torch.empty(256, k, device='hggc', dtype=torch.bfloat16)
    w = torch.empty(n, k, device='hggc', dtype=torch.bfloat16)
    out = torch.full((512, n), 7, device='hggc', dtype=torch.bfloat16)
    cold = torch.hggc.CUDAGraph()
    try:
        with torch.hggc.graph(cold):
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
        source = torch.randn(lm, k, device='hggc', dtype=torch.bfloat16)
        weight = torch.randn(n, k, device='hggc', dtype=torch.bfloat16)
        result = torch.empty(m, n, device='hggc', dtype=torch.bfloat16)
        deep_gemm.bf16_all_gather_gemm_nt(source, weight, result, workspace=workspace)
        torch.hggc.synchronize()
        graph = torch.hggc.CUDAGraph()
        with torch.hggc.graph(graph):
            deep_gemm.bf16_all_gather_gemm_nt(source, weight, result, workspace=workspace)
        banks[m] = (source, weight, result, graph)
    for trial in range(3):
        if trial:
            workspace.reset_state()
        for step, m in enumerate((512, 128, 512, 256, 512)):
            source, weight, result, graph = banks[m]
            generator = torch.Generator(device='hggc').manual_seed(92000 + rank * 1000 + trial * 10 + step)
            source.copy_(torch.randn(source.shape, device='hggc', dtype=torch.bfloat16, generator=generator))
            weight.copy_(torch.randn(weight.shape, device='hggc', dtype=torch.bfloat16, generator=generator))
            gathered = torch.empty(m, k, device='hggc', dtype=torch.bfloat16)
            dist.all_gather_into_tensor(gathered, source, group=group)
            expected = (gathered.float() @ weight.float().T).to(torch.bfloat16)
            graph.replay()
            torch.hggc.synchronize()
            records.append(dict(trial=trial, m=m, route=implementation(workspace).selected_backend(m, n, k), **errors(result, expected, 2)))
    banks.clear()
    del graph, cold
    torch.hggc.synchronize()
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
    ws = deep_gemm.get_workspace_for_all_gather_gemm(group, m, k, backend="ce")
    owner = weakref.ref(implementation(ws))
    source = torch.empty((m // group.size(), k), device="hggc", dtype=torch.bfloat16)
    weight = torch.empty((n, k), device=source.device, dtype=source.dtype)
    output = torch.empty((m, n), device=source.device, dtype=source.dtype)
    mode = deep_gemm._C.get_compile_mode()
    deep_gemm._C.set_compile_mode(1)
    try:
        deep_gemm.bf16_all_gather_gemm_nt(source, weight, output, workspace=ws)
    finally:
        deep_gemm._C.set_compile_mode(mode)
    torch.hggc.synchronize()
    dist.barrier()
    # No communication was launched, so disposal needs no collective close.
    del ws
    gc.collect()
    assert owner() is None, "compile-only native plan retains its workspace"
    return dict(compile_only_workspace_released=True)


def check_ce_rejection_reuse(group):
    world, k, n = group.size(), 512, 128
    rows, m = 4, world * 4
    ws = deep_gemm.get_workspace_for_all_gather_gemm(group, m, k, backend='ce')
    impl = implementation(ws)
    x = torch.randn(rows, k, device='hggc', dtype=torch.bfloat16)
    weight = torch.randn(n, k, device='hggc', dtype=torch.bfloat16)
    output = torch.full((m, n), 7, device='hggc', dtype=torch.bfloat16)
    graph = None
    try:
        before = impl._epochs.clone()
        invalid = (deep_gemm.get_num_sms(), 256, 256, 64, 16, 16, 2, (0, 0, 0))
        try:
            deep_gemm.bf16_all_gather_gemm_nt(x, weight, output, workspace=ws, configs=invalid)
        except RuntimeError as error:
            assert 'thread capacity' in str(error)
        else:
            raise AssertionError('oversized BF16 consumer was accepted')
        torch.hggc.synchronize()
        assert torch.equal(before, impl._epochs), 'rejected BF16 consumer advanced the CE epoch'
        assert bool((output == 7).all()), 'rejected BF16 consumer changed output'
        valid = (deep_gemm.get_num_sms(), 32, 64, 64, 16, 32, 2, (0, 0, 0))
        call = lambda: deep_gemm.bf16_all_gather_gemm_nt(x, weight, output, workspace=ws, configs=valid)
        call()
        torch.hggc.synchronize()
        graph = torch.hggc.CUDAGraph()
        with torch.hggc.graph(graph):
            call()
        x.normal_()
        gathered = torch.empty(m, k, device=x.device, dtype=x.dtype)
        dist.all_gather_into_tensor(gathered, x, group=group)
        expected = gathered @ weight.T
        graph.replay()
        torch.hggc.synchronize()
        check_output(output, expected)
    finally:
        del graph
        torch.hggc.synchronize()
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
    # A resident grid may iterate over more N tiles than there are CUs.
    # Force that boundary independently of the automatic tile cost model.
    shape = (tp * 17, (deep_gemm.get_num_sms() + 1) * 64, 4096)
    plan = deep_gemm._C._gemm_comm_bf16_gemm_ag_config(*shape, tp)
    plan.update(route="resident", resident=(64, 64, 16, 16, 3, tp),
                block_k=64, warp_k=0, weight_stages=2, persistent=True)
    with patch.object(deep_gemm._C, "_gemm_comm_bf16_gemm_ag_config", side_effect=lambda *unused: dict(plan)):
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
        plan = deep_gemm._C._gemm_comm_bf16_gemm_ag_config(*shape, tp)
        plan.update(route="ce", resident=None,
                    selected=deep_gemm._C._gemm_comm_bf16_gemm_ag_config(
                        *shape, tp, (deep_gemm.get_num_sms(), 128, 256, 64, 32, 64, 4, (0, 0, 0)))["selected"],
                    chunk_rows=chunk_rows, vector_store=False)
        with patch.object(deep_gemm._C, "_gemm_comm_bf16_gemm_ag_config", side_effect=lambda *unused: dict(plan)):
            records.append(check_case(group, args, "bf16", shape, wrap=True))
    # Exercise full-K decode and its split-K scratch across retained epochs.
    for m in (8, 16):
        records.append(check_case(group, args, "bf16", (m, 256, 7168), wrap=True, source_offset=1))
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
    plan = deep_gemm._C._gemm_comm_bf16_gemm_ag_config(tp * 257, 256, 7168, tp)
    native = plan["native_selected"]
    if plan["route"] == "ce" and plan["selected"][0][3] == native[0][3]:
        assert plan["selected"][1] == native[1], "CE validation dropped native warp-K partitioning"
    if plan["route"] == "ce" and 257 >= native[0][1] and 257 % native[0][1] == 1:
        assert plan["selected"][0][1] <= native[0][1], "tail folding grew an already foldable native tile"
    assert deep_gemm._C._gemm_comm_bf16_gemm_ag_config(tp * 17, 1030, 16384, tp)["route"] == "ce"
    records.append(check_case(group, args, "bf16", (tp * 17, 1030, 16384), wrap=True))
    if tp == 8:
        records.append(check_case(group, args, "bf16", (8192, 1024, 512), wrap=True))
    return records


def check_promotion(m, n, k):
    generator = torch.Generator(device="hggc").manual_seed(19237 + m)
    x = torch.empty(m, k, device="hggc")
    w = torch.empty(n, k, device="hggc")
    qa = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    qw = torch.empty_like(w, dtype=torch.float8_e4m3fn)
    sa = torch.empty(m, 1, device="hggc")
    sw = torch.empty(n, 1, device="hggc")
    out = torch.empty(m, n, device="hggc", dtype=torch.bfloat16)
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
            graph = torch.hggc.CUDAGraph()
            with torch.hggc.graph(graph):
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
    # A mostly cancelling long dot exposes truncated TC accumulation which
    # ordinary random inputs can keep within the relative-error tolerance.
    x = torch.ones(32, k, device="hggc")
    w = torch.ones(256, k, device="hggc")
    x[:, ::8] = 1.125
    w[:, k // 2:] = -1
    w[:, -128:] = 1
    qa, sa, da = quantize_channelwise_reference(x)
    qw, sw, dw = quantize_channelwise_reference(w)
    out = torch.empty(32, 256, device="hggc", dtype=torch.bfloat16)
    deep_gemm.fp8_gemm_nt((qa, sa), (qw, sw), out)
    check_output(out, (da @ dw.T).bfloat16())
    return dict(m=m, n=n, k=k, relative=worst, changed_input_graph=True, cancellation=True)


def check_channelwise(args, group):
    tp = group.size()
    records = [check_case(group, args, "channelwise", shape, route, wrap=wrap,
                        imbalance=route == "native")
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
        records.append(check_promotion(80, 24832, 7168))
    dist.barrier()
    records.extend(check_fp8_api(group, "channelwise", k, chunk)
                   for k, chunk in ((128, 0), (256, 0), (256, 2), (512, 0)))
    return records


def check_blockwise_scale_math(group):
    """Check native BK512 and fused scaling against decoded FP32 math."""
    rank, tp = group.rank(), group.size()
    m, n, k = tp * 5, 256, 2560
    generator = torch.Generator(device="hggc").manual_seed(18203)
    raw = torch.randn(m, k, device="hggc", dtype=torch.bfloat16, generator=generator)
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
    torch.hggc.synchronize()
    check_output(output, expected)
    ws = deep_gemm.get_workspace_for_all_gather_gemm(group, m, k, mode="blockwise", n=n)
    try:
        source = raw.chunk(tp)[rank].contiguous()
        output.fill_(float("nan"))
        execute(ws, "blockwise", source, weight, output)
        torch.hggc.synchronize()
        check_output(output, expected)
    finally:
        ws.close()
    return dict(independent_float32_reference=True, native_bk512=True, m=m, n=n, k=k)


def check_blockwise(args, group):
    tp = group.size()
    inline = {2: (258, 13568, 6144), 4: (260, 8192, 7168), 8: (264, 6784, 6144)}[tp]
    records = [check_case(group, args, "blockwise", shape, route, wrap=wrap,
                        imbalance=route == "native")
               for shape, route, wrap in [
                   ((tp * 20, 2304, 1536), "auto", True),
                   ((tp * 4, 8192, 1536), "auto", True),
                   ((tp * 65, 12288, 512), "auto", True),
                   ((tp * 3, 2048, 2560), "auto", False),
                   ((tp * 257, 256, 7168), "auto", True),
                   ((tp * 384, 4608, 4096), "auto", True),
                   ((tp * 1024, 512, 7168), "rank_tail", True),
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
    start, stop = torch.hggc.Event(enable_timing=True), torch.hggc.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        graph.replay()
    stop.record()
    stop.synchronize()
    sample = torch.tensor(start.elapsed_time(stop) * 1000 / (iterations * repeats), device="hggc")
    dist.all_reduce(sample, op=dist.ReduceOp.MAX)
    return float(sample)


def benchmark_case(group, args, precision, m):
    rank, tp = group.rank(), group.size()
    n, k = args.n, args.k
    assert m > 0 and m % tp == 0
    rng = torch.Generator(device="hggc").manual_seed(98221 + rank)
    x = torch.randn((m // tp, k), device="hggc", dtype=torch.bfloat16, generator=rng)
    weight = make_weight(n, k, precision, rng)
    gathered = torch.empty((m, k), device="hggc", dtype=torch.bfloat16)
    expected = torch.empty((m, n), device="hggc", dtype=torch.bfloat16)
    output = torch.empty_like(expected)
    ws = workspace(group, precision, m, n, k, args.route)
    if precision != "bf16":
        import sgl_kernel

        codes = torch.empty((m, k), device="hggc", dtype=torch.float8_e4m3fn)
        scales = torch.empty((m, 1 if precision == "channelwise" else k // 128), device="hggc")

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
        torch.hggc.synchronize()
        check_output(output, expected)
        # A batch can conceal a stale first result with later correct calls.
        # Check one complete call after changing inputs before measuring batches.
        for function in (baseline, optimized):
            graph = torch.hggc.CUDAGraph()
            with torch.hggc.graph(graph):
                function()
            single_calls.append(graph)
        for _ in range(3):
            x.normal_(generator=rng)
            expected.fill_(float("nan"))
            output.fill_(float("nan"))
            for graph in single_calls:
                graph.replay()
            torch.hggc.synchronize()
            check_output(output, expected)
        single_calls.clear()
        del graph
        for label, function in (("baseline", baseline), ("optimized", optimized)):
            graphs[label] = []
            for _ in range(captures):
                graph = torch.hggc.CUDAGraph()
                with torch.hggc.graph(graph):
                    for _ in range(args.repeats):
                        function()
                graphs[label].append(graph)
        # Exclude first-replay initialization from both complete call paths.
        # Keep the same warmup count and timing order for every implementation.
        for graph in (item for collection in graphs.values() for item in collection):
            for _ in range(3):
                graph.replay()
        torch.hggc.synchronize()
        check_output(output, expected)
        # Validate every captured graph with fresh activations and poisoned
        # outputs; rechecking the eager result cannot detect a missing node.
        x.normal_(generator=rng)
        for capture in range(captures):
            expected.fill_(float("nan"))
            output.fill_(float("nan"))
            graphs["baseline"][capture].replay()
            graphs["optimized"][capture].replay()
            torch.hggc.synchronize()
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
        torch.hggc.synchronize()
        check_output(output, expected)
        return dict(precision=precision, tp=tp, m=m, n=n, k=k,
                    baseline_us=baseline_us, optimized_us=optimized_us,
                    speedup=baseline_us / optimized_us, samples_us=samples,
                    iterations=args.iterations, repeats=args.repeats, samples=args.samples, captures=captures, capture_medians_us={name: [statistics.median(samples[name][i::captures]) for i in range(captures)] for name in samples},
                    changed_input_graph=True, workspace=type(ws).__name__,
                    actual_plan=dict(implementation(ws)._heuristic_plan(m, n, k))
                    if precision == "bf16" and hasattr(implementation(ws), "_heuristic_plan") else None)
    finally:
        single_calls.clear()
        graphs.clear()
        del graph
        torch.hggc.synchronize()
        ws.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bf16", "channelwise", "blockwise", "all"), default="all")
    parser.add_argument("--route", choices=("auto", "packet", "native"), default="auto", help="benchmark transport")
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
    if args.steps < 4 or min(args.iterations, args.repeats, args.samples) < 1:
        parser.error("steps must be at least four and timing counts must be positive")
    torch.hggc.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.hggc.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    group = dist.group.WORLD
    try:
        tp = group.size()
        if tp not in (2, 4, 8):
            raise ValueError("TP must be 2, 4 or 8")
        precisions = ("bf16", "channelwise", "blockwise") if args.precision == "all" else (args.precision,)
        if args.benchmark:
            args.n = args.n if args.n is not None else {2: 6944, 4: 3472, 8: 1928}[tp]
            records = [benchmark_case(group, args, precision, m) for precision in precisions for m in args.ms]
            if group.rank() == 0:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(dict(validation="PASS", results=records,
                    baseline="BF16 PCCL AllGather -> torch.mm; FP8: BF16 PCCL AllGather -> SGLang quant -> default fp8_gemm_nt",
                    timing="median of max-rank complete Graph calls", package=deep_gemm.__file__,
                    device=torch.hggc.get_device_name()), indent=2) + "\n")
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
                    results = [check_case(group, args, precision, shape, route, wrap=True)
                               for shape, route in cases]
                    if precision != "bf16":
                        results.append(check_fp8_api(group, precision))
                    else:
                        results.append(check_compile_only_release(group))
                else:
                    results = checks[precision](args, group)
                records.append(dict(precision=precision, checks=results))
            finish(args, records)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
