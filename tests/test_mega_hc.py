from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import deep_gemm
from deep_gemm.testing import assert_bitwise_equal, bench, calc_diff


def make_weights(hidden, device='cuda'):
    k, rank = 4 * hidden, hidden // 8

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    return (rand(k) * 0.05, rand(rank, k) / math.sqrt(k), rand(4, k) / math.sqrt(k),
            rand(k, rank) / math.sqrt(rank))


def make_case(tokens=8, hidden=2560, seed=2026, flat=False, eps=1e-6):
    torch.manual_seed(seed)
    k = 4 * hidden
    raw = make_weights(hidden)
    x = torch.randn(tokens, hidden, device='cuda', dtype=torch.bfloat16)
    shape = (tokens, k) if flat else (tokens, 4, hidden)
    residual = torch.randn(shape, device='cuda', dtype=torch.bfloat16)
    gate = torch.rand(tokens, 4, device='cuda', dtype=torch.float32) * 2
    weights = deep_gemm.pack_mega_hc_weights(*raw)
    inputs = dict(x=x, residual=residual, gate=gate, weights=weights, rmsnorm_eps=eps)
    outputs = dict(new_residual=torch.empty_like(residual), new_normed=torch.empty_like(residual),
                   new_gate=torch.empty_like(gate), y_bf16=torch.empty_like(x))
    return inputs, outputs, raw


def hc_reference(x, residual, gate, norm, down, gate_weight, up, eps):
    m, h = x.shape
    new_residual = torch.addcmul(
        residual.view(m, 4, h).float(), x.float()[:, None], gate[:, :, None]
    ).bfloat16()
    new_normed = F.rms_norm(new_residual.float(), (h,), eps=eps) * (1 + norm.float().view(4, h))
    new_normed = new_normed.bfloat16().view(m, 4 * h)
    scaled = F.linear(new_normed.float(), down.float()).bfloat16().float() * 0.25
    act = F.silu(scaled).bfloat16()
    logits = F.linear(act.float(), up.float())
    y_bf16 = (logits.sigmoid() * new_normed.float()).view(m, 4, h).mean(1).bfloat16()
    new_gate = 2 * torch.sigmoid(F.linear(new_normed.float(), gate_weight.float()) * 0.25)
    return dict(new_residual=new_residual.view_as(residual), new_normed=new_normed.view_as(residual),
                new_gate=new_gate, y_bf16=y_bf16)


def check_correctness(inputs, outputs, raw):
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        ref = hc_reference(inputs['x'], inputs['residual'], inputs['gate'], *raw, inputs['rmsnorm_eps'])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    for name, expected in ref.items():
        actual = outputs[name]
        diff = float(calc_diff(actual, expected))
        relative = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-8)
        assert diff < 5e-5 and relative < 0.002, (inputs['x'].shape, name, diff, relative.item())


def check_pack(hidden, check_accuracy=True, cpu=False, refresh=False):
    device = 'cpu' if cpu else 'cuda'
    raw = make_weights(hidden, device)
    packed = deep_gemm.pack_mega_hc_weights(*raw)
    if refresh:
        raw = make_weights(hidden, device)
        new = deep_gemm.pack_mega_hc_weights(*raw, out=packed)
        assert all(a.data_ptr() == b.data_ptr() for a, b in zip(packed, new))
    if not check_accuracy:
        return
    norm, projection, decode, prefill = packed
    rank = hidden // 8
    assert torch.equal(norm, raw[0]) and norm.data_ptr() != raw[0].data_ptr()
    assert torch.equal(projection[:rank], raw[1])
    assert torch.equal(projection[rank:rank + 4], raw[2])
    assert not torch.count_nonzero(projection[rank + 4:])
    assert torch.equal(decode.permute(1, 5, 0, 2, 4, 3, 6).reshape_as(raw[3]), raw[3])
    assert torch.equal(prefill.permute(1, 5, 0, 4, 2, 3, 6).reshape_as(raw[3]), raw[3])


def expect_rejection(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (TypeError, RuntimeError):
        return
    raise AssertionError(f'{fn.__name__} accepted invalid arguments')


@contextmanager
def sm_budget(sms):
    previous = deep_gemm.get_num_sms() if sms is not None else None
    try:
        if sms is not None:
            deep_gemm.set_num_sms(sms)
        yield
    finally:
        if previous is not None:
            deep_gemm.set_num_sms(previous)


def check_interface():
    inputs, outputs, raw = make_case()
    call = {**inputs, **outputs}
    misaligned = torch.empty(inputs['x'].numel() + 1, device='cuda', dtype=torch.bfloat16)[1:]
    for key, bad in (
        ('x', misaligned.view_as(inputs['x'])),
        ('x', inputs['x'][:1].expand(32769, -1)),
        ('rmsnorm_eps', 0.), ('rmsnorm_eps', -1.),
        ('rmsnorm_eps', float('nan')), ('rmsnorm_eps', float('inf')),
        ('gate', None),
        ('gate', (inputs['residual'], inputs['weights'][1][-4:])),
        ('gate', inputs['gate'][:, :3].contiguous()),
        ('gate', inputs['gate'].bfloat16()),
        ('residual', inputs['residual'][:, :3]),
        ('x', inputs['x'].t().contiguous().t()),
        ('weights', make_case(hidden=2048)[0]['weights']),
        ('y_bf16', inputs['x']),
        ('y_bf16', torch.from_dlpack(inputs['x'])),
        ('new_normed', outputs['new_residual']),
        ('new_residual', inputs['residual']),
        ('new_gate', inputs['gate']),
        ('new_gate', inputs['gate'].cpu()),
    ):
        expect_rejection(deep_gemm.mega_hc, **{**call, key: bad})
    if torch.cuda.device_count() > 1:
        with torch.cuda.device((torch.cuda.current_device() + 1) % torch.cuda.device_count()):
            expect_rejection(deep_gemm.mega_hc, **call)
    params = dict(zip(('norm_weight', 'down_weight', 'gate_weight', 'up_weight'), raw))
    n, p, d, u = inputs['weights']
    for out in ((n, p, d, d), (raw[0], p, d, u), (n, p, raw[-1].view_as(d), u), (n, p, d, u.float())):
        expect_rejection(deep_gemm.pack_mega_hc_weights, **params, out=out)
    expect_rejection(deep_gemm.pack_mega_hc_weights, **{**params, 'down_weight': raw[1][:-1]})
    # DLPack can rewrap overlapping memory as independent storage objects.
    for hidden in (2048, 2560):
        cpu_weights = make_weights(hidden, 'cpu')
        norm, proj, decode, prefill = deep_gemm.pack_mega_hc_weights(*cpu_weights)
        buf = torch.empty(decode.numel() + 8, dtype=decode.dtype)
        for a, b in ((decode, torch.from_dlpack(decode)),
                     (buf[:-8].view_as(decode), torch.from_dlpack(buf[8:]).view_as(prefill)),
                     (torch.from_dlpack(cpu_weights[-1]).view_as(decode), prefill)):
            expect_rejection(deep_gemm.pack_mega_hc_weights, *cpu_weights, out=(norm, proj, a, b))
    # Keep the positional ABI in sync with the documented state-first order.
    args = (inputs['x'], inputs['residual'], inputs['gate'], inputs['weights'],
            outputs['new_residual'], outputs['new_normed'], outputs['new_gate'], outputs['y_bf16'])
    expect_rejection(deep_gemm.mega_hc, *args[:-2], args[-1], args[-2])
    expect_rejection(deep_gemm.mega_hc, *args, 1e-6)
    expect_rejection(deep_gemm.mega_hc, *args, eps=1e-6)
    result = deep_gemm.mega_hc(*args)
    assert result is None
    check_correctness(inputs, outputs, raw)
    # A cached decode plan must not bypass the configured SM budget.
    deep_gemm.mega_hc(**call)
    with sm_budget(1):
        try:
            deep_gemm.mega_hc(**call)
        except RuntimeError as error:
            assert '39-SM' in str(error)
        else:
            raise AssertionError('MegaHC accepted insufficient cooperative resources')
    inputs, outputs, _ = make_case(tokens=0)
    deep_gemm.mega_hc(**inputs, **outputs)


def check_compile_only(tokens):
    inputs, outputs, _ = make_case(tokens)
    for t in outputs.values():
        t.fill_(42)
    mode = deep_gemm.get_compile_mode()
    try:
        deep_gemm.set_compile_mode(1)
        deep_gemm.mega_hc(**inputs, **outputs)
    finally:
        deep_gemm.set_compile_mode(mode)
    assert all(torch.all(t == 42) for t in outputs.values())


@torch.no_grad()
def check(tokens, hidden=2560, benchmark=False, graph_check=False, flat=False, check_accuracy=True,
          eps=1e-6):
    inputs, outputs, raw = make_case(tokens, hidden, flat=flat, eps=eps)
    if not tokens or deep_gemm.get_compile_mode() == 1 or os.environ.get('HGGC_WARM_UP'):
        deep_gemm.mega_hc(**inputs, **outputs)
        return
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        deep_gemm.mega_hc(**inputs, **outputs)
        if check_accuracy:
            check_correctness(inputs, outputs, raw)
        if (graph_check and check_accuracy) or benchmark:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                deep_gemm.mega_hc(**inputs, **outputs)
            for _ in range(2):
                inputs['x'].normal_()
                inputs['gate'].uniform_(0, 2)
                graph.replay()
                if not check_accuracy:
                    continue
                check_correctness(inputs, outputs, raw)
                replay = {k: v.clone() for k, v in outputs.items()}
                deep_gemm.mega_hc(**inputs, **outputs)
                for name in replay:
                    assert_bitwise_equal(outputs[name], replay[name], name)
            if benchmark:
                # Measure the entire graph, including the overlap between Norm and Down.
                t = bench(graph.replay, num_tests=100 if tokens <= 64 else 20)
                print(f' > Performance (tokens={tokens}, hidden={hidden}): {t * 1e6:.2f} us', flush=True)
    stream.synchronize()
    print(f' > Passed (tokens={tokens}, hidden={hidden})', flush=True)


@torch.no_grad()
def check_chain(tokens, hidden=2560):
    # The second boundary consumes the gate produced by the first.
    a, ao, aw = make_case(tokens, hidden, seed=11, eps=0.125)
    b, bo, bw = make_case(tokens, hidden, seed=12, eps=0.0625)
    b.update(residual=ao['new_residual'], gate=ao['new_gate'])

    def launch():
        deep_gemm.mega_hc(**a, **ao)
        deep_gemm.mega_hc(**b, **bo)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        for _ in range(2):
            a['gate'].uniform_(0, 2)
            bw = make_weights(hidden)
            deep_gemm.pack_mega_hc_weights(*bw, out=b['weights'])
            for t in (*ao.values(), *bo.values()):
                t.fill_(float('nan'))
            graph.replay()
            check_correctness(a, ao, aw)
            check_correctness(b, bo, bw)
            saved = {k: t.clone() for k, t in ao.items()}
            deep_gemm.mega_hc(**b, **bo)
            for name, t in ao.items():
                assert_bitwise_equal(t, saved[name], name)
    stream.synchronize()

    # Unrelated invocations on different streams need private temporary state.
    b.update(residual=torch.randn_like(a['residual']), gate=torch.rand_like(ao['new_gate']))
    side = torch.cuda.Stream()
    for s in (stream, side):
        s.wait_stream(torch.cuda.current_stream())
    # Capture on the warmed stream, then replay on a side stream while the
    # capture stream issues eager calls with the same shape and different data.
    independent = torch.cuda.CUDAGraph()
    with torch.cuda.graph(independent, stream=stream):
        deep_gemm.mega_hc(**b, **bo)
    for i in range(3):
        with torch.cuda.stream(stream):
            deep_gemm.mega_hc(**a, **ao)
        with torch.cuda.stream(side):
            if i == 0:
                deep_gemm.mega_hc(**b, **bo)
            else:
                independent.replay()
    stream.synchronize()
    side.synchronize()
    check_correctness(a, ao, aw)
    check_correctness(b, bo, bw)
    # Fully padded rows must survive nonzero norm offsets and both projections.
    b['x'][-1].zero_()
    b['residual'][-1].zero_()
    deep_gemm.mega_hc(**b, **bo)
    for name in ('new_residual', 'new_normed', 'y_bf16'):
        assert not torch.count_nonzero(bo[name][-1])
    assert torch.equal(bo['new_gate'][-1], torch.ones_like(bo['new_gate'][-1]))


class DecodeResets(TorchDispatchMode):
    """Observe counter allocations without adding test hooks to the runtime."""

    def __init__(self):
        super().__init__()
        self.states = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func is torch.ops.aten.zeros.default and kwargs.get('dtype') == torch.int32:
            self.states.append(result)
        return result


def check_decode_rollover():
    # A check-in worker can have eager counters on every pooled stream.
    # Start with an empty cache and use the same module paths and device.
    child = ("import json, sys; sys.path[:] = json.loads(sys.argv[1]); "
             "import torch; torch.cuda.set_device(int(sys.argv[2])); "
             "from test_mega_hc import _check_decode_rollover; _check_decode_rollover()")
    subprocess.run([sys.executable, '-c', child, json.dumps(sys.path), str(torch.cuda.current_device())],
                   check=True, timeout=600)


@torch.no_grad()
def _check_decode_rollover():
    # PR #390: switch from 12 to 16 splits at wrap. Also exercise 13 splits
    # and the other hidden size with 16 splits.
    shapes = [(64, 2560), (6, 2560), (8, 2560), (1, 2048)]
    cases = [make_case(m, h, seed=110 + i) for i, (m, h) in enumerate(shapes)]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def launch(i):
        inputs, outputs, _ = cases[i]
        deep_gemm.mega_hc(**inputs, **outputs)

    def cross_zero(states):
        # After one launch every published word is 512. Negating the
        # actual state preserves untouched zeros, including unused flags.
        for i, state in enumerate(states):
            state.mul_(-2 if i == 0 else -1)
        # Force new results at wrap even though the output addresses are reused.
        for _, outputs, _ in cases:
            for tensor in outputs.values():
                tensor.fill_(float('nan'))
        launch(0)  # M=64 ends one generation before wrap.
        launch(1)  # M=6 wraps to zero immediately after M=64.
        launch(0)
        launch(2)
        launch(3)

    def verify(states):
        for state, case in zip(states, cases):
            assert not torch.count_nonzero(state), 'expected a wrapped epoch'
            check_correctness(*case)

    with torch.cuda.stream(stream):
        with DecodeResets() as eager:
            for i in range(len(cases)):
                launch(i)
        assert len(eager.states) == len(cases), len(eager.states)
        cross_zero(eager.states)
        verify(eager.states)
        for i, case in enumerate(cases):
            launch(i)
            check_correctness(*case)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        with DecodeResets() as captured:
            for i in range(len(cases)):
                launch(i)
        assert len(captured.states) == len(cases)
        cross_zero(captured.states)

    stream.synchronize()
    for _ in range(5):
        for inputs, _, _ in cases:
            inputs['gate'].uniform_(0, 2)
        graph.replay()
        verify(captured.states)
    print(' > Decode rollover passed (graph replays=5, eager injection=True)', flush=True)


@torch.no_grad()
def check_decode_capture():
    # At H=2560 the 13-split group spans 16-, 32-, 64- and 128-row
    # tiles. The two hidden sizes must keep separate 16-split groups.
    shapes = [(1, 2560), (8, 2560), (1, 2048), (24, 2560), (51, 2560), (96, 2560), (4, 2560)]
    batches = [[make_case(m, h, seed=seed + i) for i, (m, h) in enumerate(shapes)]
               for seed in (11, 21)]
    stream, side = torch.cuda.Stream(), torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def launch(batch):
        for inputs, outputs, _ in batch:
            deep_gemm.mega_hc(**inputs, **outputs)

    with torch.cuda.stream(stream):
        launch(batches[0])
    graphs = []
    for batch in batches:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), DecodeResets() as resets:
            launch(batch)
            launch(batch)
        assert len(resets.states) == 3, len(resets.states)
        del resets
        graphs.append(graph)

    # Drop the capture cache with an eager call, then replay both graphs
    # concurrently. Neither may use the other's counters or eager state.
    with torch.cuda.stream(stream):
        launch(batches[0])
    stream.synchronize()
    for _ in range(3):
        for s, graph, batch in zip((stream, side), graphs, batches):
            with torch.cuda.stream(s):
                for inputs, _, _ in batch:
                    inputs['gate'].uniform_(0, 2)
                graph.replay()
        stream.synchronize()
        side.synchronize()
        for batch in batches:
            for inputs, outputs, raw in batch:
                check_correctness(inputs, outputs, raw)


def _check_decode_memory_released(baseline):
    # Graph user object destruction is asynchronous. Do not issue another
    # decode on these streams, as that could hide stale cache ownership.
    deadline = time.monotonic() + 5
    while torch.cuda.memory_allocated() > baseline and time.monotonic() < deadline:
        time.sleep(0.01)
    retained = torch.cuda.memory_allocated() - baseline
    assert retained <= 0, f'graph teardown retained {retained} bytes'


@torch.no_grad()
def check_decode_teardown():
    inputs, outputs, raw = make_case(8)
    streams = [torch.cuda.Stream() for _ in range(8)]
    # Account for persistent eager state before measuring graph allocations.
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            deep_gemm.mega_hc(**inputs, **outputs)
        stream.synchronize()
    # Include any persistent workspace used by the reference on the replay stream.
    with torch.cuda.stream(streams[0]):
        check_correctness(inputs, outputs, raw)
    baseline = torch.cuda.memory_allocated()
    for stream in streams:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            deep_gemm.mega_hc(**inputs, **outputs)
        graph.replay()
        torch.cuda.synchronize()
        graph.reset()
    _check_decode_memory_released(baseline)

    # Keep inputs and outputs alive, but drop the graph while its counters
    # are still in use. Capture enough work to observe an outstanding replay.
    stream = streams[0]
    with torch.cuda.stream(stream):
        done = torch.cuda.Event()
        done.record(stream)  # Avoid lazy event creation between replay and reset.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(96):
                deep_gemm.mega_hc(**inputs, **outputs)
        inputs['gate'].uniform_(0, 2)
        for tensor in outputs.values():
            tensor.fill_(float('nan'))
        stream.synchronize()
        # Retry only if host scheduling let the whole replay finish first.
        for _ in range(3):
            graph.replay()
            done.record(stream)
            pending = not done.query()
            if pending:
                break
        graph.reset()
        stream.synchronize()
        assert pending, 'replay completed before graph reset'
        check_correctness(inputs, outputs, raw)
    _check_decode_memory_released(baseline)
    print(' > In-flight decode teardown passed (pending at reset, four outputs, memory released)', flush=True)


def check_structured():
    inputs, outputs, raw = make_case(6, flat=True)
    inputs['gate'].copy_(torch.tensor([.25, .5, 1., 1.5], device='cuda'))
    raw[0].copy_(torch.tensor([0., .125, -.25, .5], device='cuda').repeat_interleave(2560))
    for w in raw[1:]:
        w.zero_()
    deep_gemm.pack_mega_hc_weights(*raw, out=inputs['weights'])
    deep_gemm.mega_hc(**inputs, **outputs)
    check_correctness(inputs, outputs, raw)
    assert torch.equal(outputs['new_gate'], torch.ones_like(outputs['new_gate']))


def run_checkin(args, *, check_accuracy, benchmark, ref_backend):
    if args['data_type'] != torch.bfloat16:
        raise ValueError('MegaHC requires data_type:bf16')
    if check_accuracy and ref_backend != 'device':
        raise ValueError('MegaHC requires ref_backend:device')
    hidden = args.get('hidden', 2560)
    if hidden not in (2048, 2560):
        raise ValueError('MegaHC requires hidden:2048 or 2560')
    for name in ('flat', 'cpu', 'refresh'):
        if args.get(name, 0) not in (0, 1):
            raise ValueError(f'{name} requires 0 or 1')
    case = args.get('case')
    if case == 'pack':
        return check_pack(hidden, check_accuracy, cpu=bool(args.get('cpu')), refresh=bool(args.get('refresh')))
    if case not in (None, 'graph', 'interface_graph', 'chain'):
        raise ValueError(f'Unsupported MegaHC case: {case}')
    with sm_budget(args.get('num_sms')):
        if case == 'interface_graph' and check_accuracy:
            check_interface()
            check_structured()
            check_decode_capture()
            check_decode_teardown()
            check_decode_rollover()
        if case == 'chain':
            if check_accuracy:
                return check_chain(args['m'], hidden)
            return check(args['m'], hidden, check_accuracy=False)
        return check(args['m'], hidden, benchmark=benchmark, graph_check=case is not None,
                     flat=bool(args.get('flat')), check_accuracy=check_accuracy,
                     eps=args.get('rmsnorm_eps', args.get('eps', 1e-6)))


def test_mega_hc(benchmark=False):
    check_interface()
    check_structured()
    check_decode_capture()
    check_decode_teardown()
    check_decode_rollover()
    for m in (8, 128, 129, 256):
        check_compile_only(m)
    for m in (24, 51, 128, 1025):
        check_chain(m)
    check_chain(129, 2048)
    # 117 resident CTAs normalize one row each. Check both sides of the tail.
    for m in (96, 117, 118, 123):
        check(m, 2560, graph_check=True, flat=m % 2 == 0, eps=0.125)
    for m in (385, 448, 481, 608, 639, 640, 641):
        check(m, 2048, graph_check=True, flat=True)
    for hidden in (2048, 2560):
        check_pack(hidden)
        check_pack(hidden, cpu=True, refresh=True)
        check(6, hidden, graph_check=True, flat=True, eps=0.125)
        for m in (1, 2, 3, 4, 6, 8, 12, 16, 17, 18, 20, 24, 25, 28, 31, 32, 33, 36, 43, 44, 48, 51, 63, 64,
                  65, 127, 128, 129, 255, 256, 257, 384, 512, 513, 768, 1024, 1025, 1536, 2048, 4096, 4097,
                  6143, 7489, 8192, 14977, 16384, 17472, 17473, 32768):
            check(m, hidden, benchmark, graph_check=True, flat=m % 2 == 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokens', type=int, help='Run one token count instead of the full suite')
    parser.add_argument('--hidden', type=int, choices=(2048, 2560))
    parser.add_argument('--eps', type=float, default=1e-6)
    parser.add_argument('--benchmark', action='store_true', help='Time the full CUDA graph after checking outputs')
    args = parser.parse_args()
    if args.tokens is None:
        if args.hidden is not None:
            parser.error('--hidden requires --tokens')
        test_mega_hc(benchmark=args.benchmark)
    else:
        check(args.tokens, args.hidden or 2560, args.benchmark, graph_check=True, eps=args.eps)
