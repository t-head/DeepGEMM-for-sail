from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F

import deep_gemm
from deep_gemm.testing import assert_bitwise_equal, bench, calc_diff


def make_case(tokens=8, hidden=2560, seed=2026, flat=False):
    torch.manual_seed(seed)
    k, rank = 4 * hidden, hidden // 8

    def rand(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.bfloat16)

    raw = (rand(k) * 0.05, rand(rank, k) / math.sqrt(k), rand(4, k) / math.sqrt(k),
           rand(k, rank) / math.sqrt(rank))
    x = rand(tokens, hidden)
    residual = rand(tokens, k) if flat else rand(tokens, 4, hidden)
    gate = torch.rand(tokens, 4, device='cuda') * 2
    inputs = dict(x=x, residual=residual, gate=gate, weights=deep_gemm.pack_mega_hc_weights(*raw))
    outputs = dict(updated=torch.empty_like(residual), normed=torch.empty_like(residual),
                   y=torch.empty_like(x), next_gate=torch.empty_like(gate))
    return inputs, outputs, raw


def hc_reference(x, residual, gate, norm, down, gate_weight, up):
    m, h = x.shape
    updated = torch.addcmul(residual.view(m, 4, h).float(), x.float()[:, None], gate[:, :, None]).bfloat16()
    normed = F.rms_norm(updated.float(), (h,), eps=1e-6) * (1 + norm.float().view(4, h))
    normed = normed.bfloat16().view(m, 4 * h)
    act = F.silu(F.linear(normed, down) * 0.25)
    logits = F.linear(act.float(), up.float())
    y = (logits.sigmoid() * normed.float()).view(m, 4, h).mean(1).bfloat16()
    next_gate = 2 * torch.sigmoid(F.linear(normed.float(), gate_weight.float()) * 0.25)
    return dict(updated=updated.view_as(residual), normed=normed.view_as(residual), y=y, next_gate=next_gate)


def check_correctness(inputs, outputs, raw):
    ref = hc_reference(inputs['x'], inputs['residual'], inputs['gate'], *raw)
    for name, expected in ref.items():
        actual = outputs[name]
        diff = float(calc_diff(actual, expected))
        relative = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-8)
        assert diff < 5e-5 and relative < 0.002, (inputs['x'].shape, name, diff, relative.item())


def check_interface():
    inputs, outputs, _ = make_case()
    call = {**inputs, **outputs}
    misaligned = torch.empty(inputs['x'].numel() + 1, device='cuda', dtype=torch.bfloat16)[1:]
    for key, bad in (
        ('x', misaligned.view_as(inputs['x'])),
        ('gate', inputs['gate'].bfloat16()),
        ('residual', inputs['residual'][:, :3]),
        ('x', inputs['x'].t().contiguous().t()),
        ('weights', make_case(hidden=2048)[0]['weights']),
        ('y', inputs['x']),
        ('normed', outputs['updated']),
        ('updated', inputs['residual']),
        ('next_gate', inputs['gate']),
        ('next_gate', inputs['gate'].cpu()),
    ):
        try:
            deep_gemm.mega_hc(**{**call, key: bad})
        except RuntimeError:
            continue
        raise AssertionError(f'MegaHC accepted invalid {key}')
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
def check(tokens, hidden=2560, benchmark=False, graph_check=False, flat=False):
    inputs, outputs, raw = make_case(tokens, hidden, flat=flat)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        deep_gemm.mega_hc(**inputs, **outputs)
        check_correctness(inputs, outputs, raw)
        if graph_check or benchmark:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                deep_gemm.mega_hc(**inputs, **outputs)
            for _ in range(2):
                inputs['x'].normal_()
                graph.replay()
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


def test_mega_hc(benchmark=False):
    check_interface()
    check_compile_only(8)
    check_compile_only(129)
    check_compile_only(256)
    for hidden in (2048, 2560):
        for m in (1, 2, 3, 4, 8, 16, 17, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 384, 512, 768, 1024,
                  1536, 2048, 4096, 4097, 6143, 7489, 8192, 14977, 16384, 17472, 17473, 32768):
            check(m, hidden, benchmark, graph_check=True, flat=m % 2 == 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokens', type=int, help='Run one token count instead of the full suite')
    parser.add_argument('--hidden', type=int, choices=(2048, 2560))
    parser.add_argument('--benchmark', action='store_true', help='Time the full CUDA graph after checking outputs')
    args = parser.parse_args()
    if args.tokens is None:
        if args.hidden is not None:
            parser.error('--hidden requires --tokens')
        test_mega_hc(benchmark=args.benchmark)
    else:
        check(args.tokens, args.hidden or 2560, args.benchmark, graph_check=True)
