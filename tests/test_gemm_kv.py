"""Single-host BF16 KV projection and input-gradient collectives."""

import argparse
from contextlib import ExitStack
import os
import statistics

import numpy as np
import torch
import torch.distributed as dist

import deep_gemm
from test_all_gather_gemm import check_output, measure
from utils import check_bf16_comm_contract, read_cmds_from_file


def check_gemm_all_gather(group):
    rows, n, k = 17, 80, 96
    world = group.size()
    workspace = deep_gemm.get_workspace_for_gemm_all_gather(group, rows * world, n)
    rng = torch.Generator(device='cuda').manual_seed(113 + group.rank())
    x = torch.randint(-2, 3, (rows, k), device='cuda', generator=rng).bfloat16()
    w = torch.randint(-2, 3, (n, k), device='cuda', generator=rng).bfloat16()
    out = x.new_full((rows * world, n), float('nan'))
    expected = torch.empty_like(out)
    dist.all_gather_into_tensor(expected, (x.float() @ w.float().T).bfloat16(), group=group)
    assert deep_gemm.bf16_gemm_nt_all_gather(x, w, out, workspace=workspace) is None
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    check_bf16_comm_contract(deep_gemm.bf16_gemm_nt_all_gather, x, w, workspace, expected)
    with np.testing.assert_raises_regex(RuntimeError, 'shape'):
        deep_gemm.bf16_gemm_nt_all_gather(x, w, out[:-1], workspace=workspace)


def check_reduce_scatter_gemm(group, rows=17, n=80, k=96):
    world = group.size()
    workspace = deep_gemm.get_workspace_for_reduce_scatter_gemm(group, rows * world, k)
    rng = torch.Generator(device='cuda').manual_seed(317 + group.rank())
    grad = torch.randint(-2, 3, (rows * world, k), device='cuda', generator=rng).bfloat16()
    w = torch.eye(k, n, device='cuda', dtype=torch.bfloat16)
    # BF16(1 + 2^-8) - 1 is zero. Rounding only after GEMM would leave 2^-8.
    grad[:, :3].zero_()
    if group.rank() == 0:
        grad[:, 0], grad[:, 1], grad[:, 2] = 1, -1, 256
    elif group.rank() == 1:
        grad[:, 0], grad[:, 2] = 2**-8, 1
    elif group.rank() == 2:
        grad[:, 2] = -256  # BF16 accumulation across ranks would lose the unit.
    w[1, 0] = 1
    out = grad.new_full((rows, n), float('nan'))
    total = grad.float()
    dist.all_reduce(total, group=group)
    shard = total.chunk(world)[group.rank()].bfloat16()
    expected = (shard.float() @ w.float()).bfloat16()
    assert deep_gemm.bf16_reduce_scatter_gemm_nn(grad, w, out, workspace=workspace) is None
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    check_bf16_comm_contract(deep_gemm.bf16_reduce_scatter_gemm_nn, grad, w, workspace, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        deep_gemm.bf16_reduce_scatter_gemm_nn(grad, w, out, workspace=workspace)
    grad.neg_()
    out.fill_(float('nan'))
    graph.replay()
    torch.testing.assert_close(out, -expected, rtol=0, atol=0)
    with np.testing.assert_raises_regex(RuntimeError, 'shape'):
        deep_gemm.bf16_reduce_scatter_gemm_nn(grad, w.T, out, workspace=workspace)
    if world > 1:
        for view in workspace._views:
            alias = view.view(torch.bfloat16)[:grad.numel()].view_as(grad)
            with np.testing.assert_raises_regex(ValueError, 'alias workspace'):
                deep_gemm.bf16_reduce_scatter_gemm_nn(alias, w, out, workspace=workspace)


def compare_serial(group, reduce, lhs, weight, out, fused):
    """Time complete single-call Graphs, alternating which path runs first."""
    rows = out.size(0) if reduce else lhs.size(0)
    partial = lhs.new_empty((rows, lhs.size(1) if reduce else out.size(1)))

    def serial():
        if group.size() == 1:
            gemm = deep_gemm.bf16_gemm_nn if reduce else deep_gemm.bf16_gemm_nt
            gemm(lhs, weight, out)
        elif reduce:
            dist.reduce_scatter_tensor(partial, lhs, group=group)
            deep_gemm.bf16_gemm_nn(partial, weight, out)
        else:
            deep_gemm.bf16_gemm_nt(lhs, weight, partial)
            dist.all_gather_into_tensor(out, partial, group=group)

    serial()
    torch.cuda.synchronize()
    baseline = torch.cuda.CUDAGraph()
    with torch.cuda.graph(baseline):
        serial()
    graphs = (baseline, fused)
    samples = [[], []]
    for graph in graphs:
        for _ in range(5):
            graph.replay()
    for step in range(7):
        for i in (step % 2, 1 - step % 2):
            dist.barrier(group)
            torch.cuda.synchronize()
            samples[i].append(measure(graphs[i], 20, 1))
    if group.rank() == 0:
        serial_us, fused_us = map(statistics.median, samples)
        name = 'ReduceScatterGemm' if reduce else 'GemmAllGather'
        print(f'{name} CP={group.size()} M={rows} T={rows * group.size()} N={out.size(1)} K={lhs.size(1)} '
              f'serial_us={serial_us:.2f} fused_us={fused_us:.2f} speedup={serial_us / fused_us:.3f}', flush=True)


def check_case(group, workspace, reduce, m, n, k, check_accuracy=True, benchmark=False):
    op = deep_gemm.bf16_reduce_scatter_gemm_nn if reduce else deep_gemm.bf16_gemm_nt_all_gather
    rows = m // group.size()
    rng = torch.Generator(device='cuda').manual_seed(839 + group.rank())
    lhs = torch.randn((m if reduce else rows, k), device='cuda', generator=rng, dtype=torch.bfloat16)
    weight = torch.randn((k, n) if reduce else (n, k), device='cuda', generator=rng, dtype=torch.bfloat16)
    out = lhs.new_full((rows if reduce else m, n), 7)
    version = out._version
    # An inference warm-up must leave communication state resettable in training.
    with torch.inference_mode():
        op(lhs, weight, out, workspace=workspace)
    if deep_gemm.get_compile_mode() == 1 or os.environ.get('HGGC_WARM_UP'):
        assert out._version == version and bool((out == 7).all())
        return
    if not check_accuracy and not benchmark:
        return
    if check_accuracy:
        if reduce:
            total = lhs.float()
            dist.all_reduce(total, group=group)
            shard = total.chunk(group.size())[group.rank()].bfloat16()
            expected = (shard.float() @ weight.float()).bfloat16()
        else:
            expected = torch.empty_like(out)
            dist.all_gather_into_tensor(expected, (lhs.float() @ weight.float().T).bfloat16(), group=group)
        check_output(out, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(lhs, weight, out, workspace=workspace)
    if check_accuracy:
        lhs.neg_()
        out.fill_(float('nan'))
        graph.replay()
        check_output(out, -expected)
    if benchmark:
        compare_serial(group, reduce, lhs, weight, out, graph)
    else:
        workspace.reset_state()
        lhs.neg_()
        graph.replay()
        check_output(out, expected)


def replay_case(item, *, check_accuracy=True, benchmark=False):
    tp, m, n, k = (item[key] for key in ('tp', 'm', 'n', 'k'))
    reduce = item['gemm_type'] == 'ReduceScatterGemm'
    if (item['gemm_type'] not in ('GemmAllGather', 'ReduceScatterGemm') or item['data_type'] != torch.bfloat16
            or item['quant_type'] != 'non_quantized' or item['layout'] != ('nn' if reduce else 'nt')):
        raise ValueError('expected BF16 GemmAllGather NT or ReduceScatterGemm NN')
    if tp not in (1, 2, 4, 8) or tp != int(os.environ.get('WORLD_SIZE', 0)) or m % tp:
        raise ValueError('KV replay requires a matching torchrun group and equal row shards')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    with ExitStack() as stack:
        if not dist.is_initialized():
            dist.init_process_group('nccl')
            stack.callback(dist.destroy_process_group)
        if 'num_sms' in item:
            stack.callback(deep_gemm.set_num_sms, deep_gemm.get_num_sms())
            deep_gemm.set_num_sms(item['num_sms'])
        group = dist.group.WORLD
        workspace = deep_gemm.GemmKVWorkspace(group, m, k if reduce else n)
        check_case(group, workspace, reduce, m, n, k, check_accuracy, benchmark)
        torch.cuda.synchronize()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--caselist')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compile-only', action='store_true')
    mode.add_argument('--benchmark', action='store_true', help='compare with serial PCCL and dense BF16 GEMM')
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    group = dist.group.WORLD
    small_rows = (64, 256, 512, 1024)
    try:
        if args.compile_only:
            deep_gemm.set_compile_mode(1)
        if args.caselist:
            cases = read_cmds_from_file(args.caselist)
            if not cases:
                raise ValueError('empty KV caselist')
            for item in cases:
                replay_case(item, benchmark=args.benchmark)
        elif args.benchmark:
            local_rows = (*small_rows, 2048, 4096, 8192, 16384, 32768)
            ws = deep_gemm.get_workspace_for_gemm_all_gather(group, max(local_rows) * group.size(), 1024)
            for rows in local_rows:
                total = rows * group.size()
                check_case(group, ws, False, total, 1024, 2048, benchmark=True)
                check_case(group, ws, True, total, 2048, 1024, benchmark=True)
        else:
            if not args.compile_only:
                check_gemm_all_gather(group)
                check_reduce_scatter_gemm(group)
                if group.size() == 2:
                    # Check exact pre-GEMM rounding on the register-sum path when CE is available.
                    check_reduce_scatter_gemm(group, rows=8176, n=1024, k=992)
            # The two directions share storage sized by global tokens and KV width.
            with torch.inference_mode():
                ws = deep_gemm.get_workspace_for_gemm_all_gather(group, 32768 + group.size(), 2560)
            # Keep the global 8K case and cover the same short shards at every group size.
            for total in sorted({8192} | {rows * group.size() for rows in small_rows}):
                check_case(group, ws, False, total, 1024, 2048)
                check_case(group, ws, True, total, 2048, 1024)
            for m, hidden, kv in (
                (group.size(), 64, 32), (257 * group.size(), 160, 96),
                # Full-attention projections use the packed K and V width, without query or gate columns.
                (256 * group.size(), 6144, 2560), (512 * group.size(), 8192, 2048),
                (8192, 2560, 1024), (8192, 5120, 2048), (8192, 8192, 2048),
                # Narrow shared and compressed KV use several row tiles per CE transfer.
                (8192, 5120, 512), (8192, 6144, 576), (32768, 7168, 256), (32768, 7168, 576),
            ):
                check_case(group, ws, False, m, kv, hidden)
                check_case(group, ws, True, m, hidden, kv)
            # A partial last K stage must still drain every packet of the previous tile.
            check_case(group, ws, False, 8192, 1024, 992)
            if group.size() > 1:
                # A small dX grid can fill idle CUs with shorter row tiles.
                check_case(group, ws, True, 1024 * group.size(), 1024, 2048)
                # Complete tiles can overlap even when the last tile has just one row.
                for m in (32768, 4097 * group.size()):
                    check_case(group, ws, False, m, 1024, 1024)
            if group.size() == 2:
                # Five output columns of tiles leave room for a partial final row tile.
                check_case(group, ws, False, 2048, 1280, 4096)
                # A wide output tile leaves little staging space after the input pipeline.
                check_case(group, ws, False, 32768, 512, 5120)
                # The final transfer has fewer rows than a full reduction tile.
                check_case(group, ws, True, 16384 - 32, 2048, 1024)
                # Exercise the register sum with partial M and K tiles.
                check_case(group, ws, True, 16384 - 32, 1024, 992)
            if group.size() > 2:
                # Split reduction stripes on both single-wave and multi-wave grids.
                for rows in (2048, 4096):
                    check_case(group, ws, True, rows * group.size(), 1024, 2048)
                # The next K loop drains two sends per step on a long grid.
                check_case(group, ws, False, 32768, 2048, 2048)
                # The last CE transfer contains fewer than three tiles and K has a partial stage.
                check_case(group, ws, True, 32768, 7168, 352)
                # A partial last column block still reduces its share of the input packets.
                check_case(group, ws, True, 4096 * group.size(), 2880, 1024)
            check_case(group, ws, True, 256, 2048, 1024)
            check_case(group, ws, True, 17 * group.size(), 80, 96)
        torch.cuda.synchronize()
        if group.rank() == 0:
            print('BF16_KV_PASS', group.size(), 'compile' if args.compile_only else 'run')
    finally:
        dist.destroy_process_group()
