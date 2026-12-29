from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import torch
import deep_gemm
from deep_gemm import bench_kineto
from deep_gemm.testing import assert_bitwise_equal, calc_diff
from deep_gemm.testing.bench import suppress_stdout_stderr


def _sinkhorn_reference(value: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    value = value.softmax(dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


def fp8_reference(x, per_token=False):
    values = x.view(x.size(0), -1, x.size(-1) if per_token else 32)
    clamped = values.abs().float().amax(dim=2).clamp_min(1e-10 if per_token else 1e-4)
    sf = clamped * (1.0 / 448.0) if per_token else clamped / 448.0
    if per_token:
        fp8 = (values.float() * (448.0 / clamped).unsqueeze(2)).to(torch.float8_e4m3fn).view_as(x)
        return fp8, sf
    bits = sf.view(torch.int32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7fffff) != 0).int()
    sf = (exponent.clamp(1, 254) << 23).view(torch.float32)
    fp8 = (values * sf.reciprocal().unsqueeze(2)).to(torch.float8_e4m3fn).view_as(x)
    return fp8, (sf.view(torch.int32) >> 23).to(torch.uint8).view(torch.int32)


def mxfp4_reference(x):
    tokens, hidden = x.shape
    values = x.view(tokens, hidden // 32, 32)
    amax_bf16 = values.abs().amax(dim=-1).to(torch.bfloat16)
    scale_inv_bf16 = (amax_bf16.float() * (1.0 / 6.0)).to(torch.bfloat16)
    bits = scale_inv_bf16.view(torch.uint16).to(torch.int32)
    biased_exp = ((bits & 0x7fff) + 0x7f) >> 7
    sf_u8 = biased_exp.to(torch.uint8)
    scale_f32 = ((254 - biased_exp) << 23).to(torch.int32).view(torch.float32)
    scaled = values.float() * scale_f32.unsqueeze(-1)
    sign = ((scaled.view(torch.int32) >> 31) & 1).to(torch.uint8)
    av = scaled.abs().clamp(max=6.0)
    code = torch.zeros_like(sign)
    code = torch.where((av > 0.25) & (av < 0.75), torch.tensor(1, dtype=torch.uint8, device=x.device), code)
    code = torch.where((av >= 0.75) & (av <= 1.25), torch.tensor(2, dtype=torch.uint8, device=x.device), code)
    code = torch.where((av > 1.25) & (av < 1.75), torch.tensor(3, dtype=torch.uint8, device=x.device), code)
    code = torch.where((av >= 1.75) & (av <= 2.5), torch.tensor(4, dtype=torch.uint8, device=x.device), code)
    code = torch.where((av > 2.5) & (av < 3.5), torch.tensor(5, dtype=torch.uint8, device=x.device), code)
    code = torch.where((av >= 3.5) & (av <= 5.0), torch.tensor(6, dtype=torch.uint8, device=x.device), code)
    code = torch.where(av > 5.0, torch.tensor(7, dtype=torch.uint8, device=x.device), code)
    nibbles = ((sign << 3) | code).view(tokens, hidden // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    return packed, sf_u8


def int8_reference(x):
    values = x.float()
    amax = values.abs().amax(dim=-1, keepdim=True)
    limit = torch.full_like(amax, 127.0)
    nonzero = amax > 0
    raw_inverse = torch.where(nonzero, limit / amax, 0.0)
    prescale = torch.isinf(raw_inverse)
    scaled_amax = torch.where(prescale, amax * 65536.0, amax)
    inverse = torch.where(nonzero, limit / scaled_amax, 0.0)
    scaled_values = torch.where(prescale, values * 65536.0, values)
    return (scaled_values * inverse).round().clamp(-127, 127).to(torch.int8), amax / limit


@torch.no_grad()
def mhc_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    shifted_prev_mix: torch.Tensor | None,
    sf_layout: str = 'bf16',
) -> dict[str, torch.Tensor]:
    new_residual = x.float().unsqueeze(1) * post_mix
    new_residual += torch.einsum(
        'tij,tih->tjh', comb_res_mix, residual.float())
    new_residual = new_residual.bfloat16()
    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        mixes = new_residual.flatten(1).float() @ fn.mT
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32
    hc_sqr_sum = new_residual.float().square().sum((1, 2))
    mixes *= torch.rsqrt(
        hc_sqr_sum / (hc_mult * x.size(1)) + hc_norm_eps).unsqueeze(1)
    scales = torch.cat((
        mix_scales[0].expand(hc_mult),
        mix_scales[1].expand(hc_mult),
        mix_scales[2].expand(hc_mult * hc_mult),
    ))
    mixes = mixes * scales + mix_bases
    new_prev_mix = mixes[:, :hc_mult].sigmoid().unsqueeze(2) + hc_pre_eps
    new_post_mix = (
        mixes[:, hc_mult:2 * hc_mult].sigmoid() * hc_post_scale
    ).unsqueeze(2)
    new_comb_res_mix = _sinkhorn_reference(
        mixes[:, 2 * hc_mult:].view(-1, hc_mult, hc_mult),
        num_sinkhorn_iters,
        sinkhorn_eps,
    )
    pre_mix = new_prev_mix if shifted_prev_mix is None else shifted_prev_mix
    norm_input = (new_residual.float() * pre_mix).sum(dim=1).bfloat16()
    norm_input_float = norm_input.float()
    y_bf16 = (
        norm_input_float
        * torch.rsqrt(norm_input_float.square().mean(1) + rmsnorm_eps).unsqueeze(1)
        * (rmsnorm_weight.float() * rmsnorm_scale)
    ).bfloat16()
    result = {
        'new_residual': new_residual,
        'new_post_mix': new_post_mix,
        'new_comb_res_mix': new_comb_res_mix,
        'y_bf16': y_bf16,
    }
    if shifted_prev_mix is not None:
        result['new_prev_mix'] = new_prev_mix
    if sf_layout in ('token', 'col', 'extra', 'token_fp4', 'col_fp4', 'extra_fp4'):
        per_token = sf_layout in ('token', 'token_fp4')
        result['y_fp8'], sf = fp8_reference(y_bf16, per_token=per_token)
        if per_token:
            result['y_token_sf'] = sf
        elif sf_layout in ('col', 'col_fp4'):
            result['y_gemm_sf'] = sf
        else:
            result.update(y_routed_sf=sf, y_shared_sf=sf)
    if sf_layout in ('fp4', 'token_fp4', 'col_fp4', 'extra_fp4'):
        result['y_fp4'], result['y_fp4_sf'] = mxfp4_reference(y_bf16)
    return result


def make_inputs(num_tokens: int, hidden: int, seed: int, shifted: bool):
    hc_mult = 4
    num_hc_outputs = hc_mult * (hc_mult + 2)
    generator = torch.Generator(device='cuda').manual_seed(seed)

    def randn(shape, dtype):
        return torch.randn(shape, dtype=dtype, device='cuda', generator=generator)

    inputs = dict(
        x=randn((num_tokens, hidden), torch.bfloat16),
        residual=randn((num_tokens, hc_mult, hidden), torch.bfloat16),
        post_mix=randn((num_tokens, hc_mult, 1), torch.float).sigmoid(),
        comb_res_mix=torch.rand((num_tokens, hc_mult, hc_mult), device='cuda', generator=generator),
        shifted_prev_mix=randn((num_tokens, hc_mult, 1), torch.float).sigmoid() if shifted else None,
        fn=randn((num_hc_outputs, hc_mult * hidden), torch.float).mul_(1e-2),
        mix_scales=randn((3,), torch.float).mul_(0.1),
        mix_bases=randn((num_hc_outputs,), torch.float).mul_(0.1),
        rmsnorm_weight=randn((hidden,), torch.float).mul_(0.1).add_(1).bfloat16(),
        hc_mult=hc_mult,
        hc_norm_eps=2e-5,
        hc_pre_eps=3e-4,
        hc_post_scale=1.25,
        sinkhorn_eps=2e-6,
        rmsnorm_eps=7e-6,
        rmsnorm_scale=1.25,
    )
    for _ in range(3):
        inputs['comb_res_mix'] /= inputs['comb_res_mix'].sum(-1, keepdim=True)
        inputs['comb_res_mix'] /= inputs['comb_res_mix'].sum(-2, keepdim=True)
    duplicates = tuple(sorted({i for i in (63, 64, 511, 512, num_tokens - 1) if 0 < i < num_tokens}))
    for name in ('x', 'residual', 'post_mix', 'comb_res_mix', 'shifted_prev_mix'):
        if duplicates and inputs[name] is not None:
            inputs[name][list(duplicates)] = inputs[name][0].clone()
    return inputs, duplicates


def make_case(tokens=64, hidden=5120, seed=2026, num_sinkhorn_iters=20,
              sf_layout='bf16', shared_sf_block_m=224, store_bf16=True, mode='shifted'):
    if sf_layout == 'bf16' and not store_bf16:
        raise ValueError('MegaMhc BF16 mode requires store_bf16=1')
    shifted = mode == 'shifted'
    inputs, duplicates = make_inputs(tokens, hidden, seed, shifted)
    inputs['num_sinkhorn_iters'] = num_sinkhorn_iters
    outputs = dict(
        new_residual=torch.empty_like(inputs['residual']),
        new_prev_mix=torch.empty_like(inputs['shifted_prev_mix']) if shifted else None,
        new_post_mix=torch.empty_like(inputs['post_mix']),
        new_comb_res_mix=torch.empty_like(inputs['comb_res_mix']),
    )
    if store_bf16:
        outputs['y_bf16'] = torch.empty_like(inputs['x'])
    if sf_layout == 'int8':
        outputs['y_int8'] = torch.empty_like(inputs['x'], dtype=torch.int8)
        outputs['y_int8_sf'] = torch.empty((tokens, 1), dtype=torch.float32, device='cuda')
    if sf_layout in ('token', 'col', 'extra', 'token_fp4', 'col_fp4', 'extra_fp4'):
        outputs['y_fp8'] = torch.empty((tokens, hidden), dtype=torch.float8_e4m3fn, device='cuda')
        if sf_layout in ('token', 'token_fp4'):
            outputs['y_token_sf'] = torch.empty((tokens, 1), dtype=torch.float32, device='cuda')
        elif sf_layout in ('col', 'col_fp4'):
            outputs['y_gemm_sf'] = torch.empty_strided(
                (tokens, hidden // 128), (1, (tokens + 3) // 4 * 4), dtype=torch.int32, device='cuda')
        else:
            rows = (tokens + shared_sf_block_m - 1) // shared_sf_block_m * ((shared_sf_block_m + 127) // 128 * 128)
            outputs['y_routed_sf'] = torch.empty((tokens, hidden // 128), dtype=torch.int32, device='cuda')
            outputs['y_shared_sf'] = torch.empty_strided(
                (rows, hidden // 128), (1, rows), dtype=torch.int32, device='cuda')[:tokens]
            inputs['shared_sf_block_m'] = shared_sf_block_m
    if sf_layout in ('fp4', 'token_fp4', 'col_fp4', 'extra_fp4'):
        outputs['y_fp4'] = torch.empty((tokens, hidden // 2), dtype=torch.uint8, device='cuda')
        outputs['y_fp4_sf'] = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device='cuda')
    return inputs, outputs, duplicates


def logical_outputs(outputs, shared_sf_block_m=0):
    result = {name: value for name, value in outputs.items() if value is not None}
    if 'y_shared_sf' in result:
        sf = result['y_shared_sf']
        tokens = sf.size(0)
        token = torch.arange(tokens, device=sf.device)
        index = token % shared_sf_block_m
        rows = token // shared_sf_block_m * ((shared_sf_block_m + 127) // 128 * 128)
        rows += index // 128 * 128 + index % 32 * 4 + index % 128 // 32
        result['y_shared_sf'] = sf.as_strided((sf.stride(1), sf.size(1)), sf.stride())[rows]
    return result


def check_correctness(actual, pytorch_ref, case):
    result = {}
    for name, value in actual.items():
        if name in ('y_fp4', 'y_fp4_sf'):
            continue
        target = pytorch_ref[name]
        if value.dtype == torch.int32:
            value, target = (v.contiguous().view(torch.uint8) for v in (value, target))
        diff = float(calc_diff(value, target))
        limit = 2e-4 if name == 'y_fp8' else 5e-5
        result[name] = dict(calc_diff=diff, limit=limit)
        assert diff < limit, f'{case}, {name=}, {diff=}, {limit=}'
    return result


def benchmark_case(inputs, outputs):
    if int(os.environ.get('DG_USE_PPU_TOOLS', 0)):
        print(' > Benchmark skipped (DG_USE_PPU_TOOLS=1)', flush=True)
        return
    if torch.cuda.get_device_capability() == (8, 0):
        # Match the column separator so the main phase excludes pre/finish.
        kernel_names = ('ppu0010_mega_mhc_tc01_pre ', 'ppu0010_mega_mhc_tc01 ',
                        'ppu0010_mega_mhc_tc01_finish ')
    else:
        with suppress_stdout_stderr(), torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            deep_gemm.mega_mhc(**inputs, **outputs)
            torch.cuda.synchronize()
        kernel_names = tuple(sorted({
            f'{e.key.split("(")[0]} ' for e in prof.key_averages()
            if 'ppu0015_mega_mhc' in e.key
        }))
        assert kernel_names, 'No Mega-mHC kernel found'
    t = bench_kineto(lambda: deep_gemm.mega_mhc(**inputs, **outputs),
                     kernel_names, suppress_kineto_output=True)
    if isinstance(t, tuple):
        assert all(phase_t > 0 for phase_t in t), f'Missing Mega-mHC phase timing: {t}'
        t = sum(t)
    tokens, hidden = inputs['x'].shape
    output = ('int8' if 'y_int8' in outputs else
              ('fp8+fp4' if 'y_fp4' in outputs else 'fp8') if 'y_fp8' in outputs else
              ('fp4' if 'y_fp4' in outputs else 'bf16'))
    mode = 'normal' if inputs['shifted_prev_mix'] is None else 'shifted'
    print(f' > Performance (mode={mode}, output={output}, tokens={tokens}, hidden={hidden}, '
          f'store_bf16={int("y_bf16" in outputs)}, '
          f'sinkhorn={inputs["num_sinkhorn_iters"]}): '
          f'{t * 1e6:.2f} us', flush=True)


def check_interface(hidden=5120, mode='shifted'):
    inputs, outputs, _ = make_case(hidden=hidden, mode=mode)
    checks = []

    def rejects(name, supplied, exception=RuntimeError):
        try:
            deep_gemm.mega_mhc(**supplied)
        except exception:
            checks.append(name)
        else:
            raise AssertionError(name + ' was accepted')

    arguments = dict(inputs, **outputs)
    rejects('required_output', {k: v for k, v in arguments.items() if k != 'y_bf16'})
    rejects('output_dtype', dict(arguments, y_bf16=outputs['y_bf16'].float()))
    rejects('output_alias', dict(arguments, y_bf16=inputs['x']))
    if mode == 'shifted':
        rejects('overlapping_outputs', dict(arguments, new_prev_mix=outputs['new_post_mix']))
    else:
        rejects('pre_mix_pair', dict(arguments, new_prev_mix=outputs['new_post_mix']))
    rejects('noncontiguous_output', dict(arguments, y_bf16=torch.empty(
        (hidden, inputs['x'].size(0)), dtype=torch.bfloat16, device='cuda').t()))
    rejects('invalid_iterations', dict(arguments, num_sinkhorn_iters=0))
    rejects('invalid_epsilon', dict(arguments, rmsnorm_eps=0.0))
    rejects('nonfinite_scale', dict(arguments, rmsnorm_scale=float('nan')))
    shared = torch.empty_like(inputs['x'])
    if mode == 'shifted' and torch.cuda.get_device_capability() == (8, 9):
        rejects('shared_dtype', dict(arguments, shared_expert=shared.float()))
        rejects('shared_shape', dict(arguments, shared_expert=shared[:-1]))
        misaligned = shared.new_empty(shared.numel() + 1)[1:].view_as(shared)
        rejects('shared_alignment', dict(arguments, shared_expert=misaligned))
        rejects('shared_output_alias', dict(arguments, shared_expert=outputs['y_bf16']))
        rejects('shared_iterations', dict(arguments, shared_expert=shared, num_sinkhorn_iters=19))
    else:
        rejects('shared_requires_shifted_m890', dict(arguments, shared_expert=shared))
    tokens = inputs['x'].size(0)
    y_fp4 = torch.empty((tokens, hidden // 2), dtype=torch.uint8, device='cuda')
    y_fp4_sf = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device='cuda')
    rejects('fp4_missing_sf', dict(arguments, y_fp4=y_fp4))
    rejects('fp4_sf_missing_fp4', dict(arguments, y_fp4_sf=y_fp4_sf))
    rejects('fp4_bad_dtype', dict(arguments, y_fp4=y_fp4.to(torch.int16), y_fp4_sf=y_fp4_sf))
    rejects('fp4_sf_bad_dtype', dict(arguments, y_fp4=y_fp4, y_fp4_sf=y_fp4_sf.float()))
    rejects('fp4_bad_shape', dict(arguments, y_fp4=torch.empty((tokens, hidden // 4), dtype=torch.uint8, device='cuda'), y_fp4_sf=y_fp4_sf))
    rejects('fp4_sf_overlap', dict(arguments, y_fp4=y_fp4, y_fp4_sf=y_fp4[:, :hidden // 32]))
    int8_inputs, int8_outputs, _ = make_case(hidden=hidden, sf_layout='int8', mode=mode)
    int8_arguments = dict(int8_inputs, **int8_outputs)
    empty_inputs, empty_outputs, _ = make_case(0, hidden, sf_layout='int8', store_bf16=False, mode=mode)
    if torch.cuda.get_device_capability() == (8, 0):
        for store_bf16 in (False, True):
            fp8_inputs, fp8_outputs, _ = make_case(hidden=hidden, sf_layout='col', store_bf16=store_bf16, mode=mode)
            rejects(f'fp8_output_store_bf16_{store_bf16}', dict(fp8_inputs, **fp8_outputs))
            fp4_inputs, fp4_outputs, _ = make_case(hidden=hidden, sf_layout='fp4', store_bf16=store_bf16, mode=mode)
            rejects(f'fp4_output_store_bf16_{store_bf16}', dict(fp4_inputs, **fp4_outputs))
        rejects('int8_requires_scale', dict(int8_arguments, y_int8_sf=None))
        rejects('scale_requires_int8', dict(int8_arguments, y_int8=None))
        rejects('int8_scale_dtype', dict(int8_arguments, y_int8_sf=int8_outputs['y_int8_sf'].half()))
        rejects('int8_scale_shape', dict(int8_arguments, y_int8_sf=int8_outputs['y_int8_sf'].flatten()))
        payload = int8_outputs['y_int8']
        misaligned = payload.new_empty(payload.numel() + 1)[1:].view_as(payload)
        rejects('int8_alignment', dict(int8_arguments, y_int8=misaligned))
        deep_gemm.mega_mhc(**empty_inputs, **empty_outputs)
    else:
        rejects('int8_requires_810e', int8_arguments)
        rejects('empty_int8_requires_810e', dict(empty_inputs, **empty_outputs))
    empty_inputs, empty_outputs, _ = make_case(0, hidden, mode=mode)
    deep_gemm.mega_mhc(**empty_inputs, **empty_outputs)
    checks.append('empty_input')
    return checks


@torch.no_grad()
def check_graph(warmup=False, mode='shifted', *, tokens=None, hidden=None):
    if hidden is None:
        hidden = 4096 if mode == 'normal' else 5120
    if tokens is None:
        token_counts = (1024,) if mode == 'normal' else (7, 37)
    else:
        token_counts = (tokens,)
    growth_tokens = max(8192 if mode == 'normal' else 257, 2 * max(token_counts))
    cross_path_cases = (1952, 128, 32) if (mode == 'shifted' and tokens is None) else ()
    if warmup:
        for num_tokens in (*token_counts, growth_tokens, *((4096, *cross_path_cases) if cross_path_cases else ())):
            check(num_tokens, hidden, benchmark=False, check_accuracy=False, mode=mode)
        return
    cases = []
    for num_tokens in token_counts:
        inputs, outputs, _ = make_case(num_tokens, hidden, mode=mode)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            deep_gemm.mega_mhc(**inputs, **outputs)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            deep_gemm.mega_mhc(**inputs, **outputs)
        # Grow eager workspace after capture; the graph must retain its addresses.
        larger_inputs, larger_outputs, _ = make_case(growth_tokens, hidden, mode=mode)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            deep_gemm.mega_mhc(**larger_inputs, **larger_outputs)
        stream.synchronize()
        larger_ref = mhc_reference(**larger_inputs)
        for name, value in logical_outputs(larger_outputs).items():
            assert torch.isfinite(value).all(), (growth_tokens, name)
            assert calc_diff(value, larger_ref[name]) < 5e-5, (growth_tokens, name)
        cases.append((num_tokens, inputs, outputs, stream, graph))
    for seed in (2027, 2028):
        expected = []
        for num_tokens, inputs, outputs, stream, graph in cases:
            updated, _, _ = make_case(num_tokens, hidden, seed=seed, mode=mode)
            for name, value in inputs.items():
                if isinstance(value, torch.Tensor):
                    value.copy_(updated[name])
            expected.append(mhc_reference(**inputs))
            for value in logical_outputs(outputs).values():
                value.zero_()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
        torch.cuda.synchronize()
        for (_, _, outputs, _, _), reference in zip(cases, expected):
            for name, value in logical_outputs(outputs).items():
                assert torch.isfinite(value).all(), name
                assert calc_diff(value, reference[name]) < 5e-5, (seed, name)
    if cross_path_cases:
        for num_tokens in cross_path_cases:
            pre_in, pre_out, _ = make_case(num_tokens, hidden, mode=mode)
            deep_gemm.mega_mhc(**pre_in, **pre_out)
        torch.cuda.synchronize()
        cross_stream = torch.cuda.Stream()
        warm_in, warm_out, _ = make_case(4096, hidden, mode=mode)
        cross_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cross_stream):
            deep_gemm.mega_mhc(**warm_in, **warm_out)
        cross_stream.synchronize()
        cross_graphs = []
        for num_tokens in cross_path_cases:
            c_in, c_out, _ = make_case(num_tokens, hidden, seed=2029, mode=mode)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cross_stream):
                deep_gemm.mega_mhc(**c_in, **c_out)
            cross_graphs.append((num_tokens, c_in, c_out, graph))
        for num_tokens, c_in, c_out, graph in cross_graphs:
            reference = mhc_reference(**c_in)
            for value in logical_outputs(c_out).values():
                value.zero_()
            cross_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cross_stream):
                graph.replay()
            cross_stream.synchronize()
            for name, value in logical_outputs(c_out).items():
                assert torch.isfinite(value).all(), (num_tokens, name)
                assert calc_diff(value, reference[name]) < 5e-5, (num_tokens, name)


@torch.no_grad()
def check_layout(tokens, hidden=5120, mode='shifted'):
    inputs, outputs, _ = make_case(tokens, hidden, mode=mode)
    token = torch.arange(tokens, device='cuda')
    route = torch.arange(4, device='cuda')
    inputs['x'].zero_()
    inputs['x'][token, (token * 131 + 31) % hidden] = 0.5
    inputs['residual'].zero_()
    inputs['residual'][token[:, None], route, (token[:, None] * 67 + route * 129) % hidden] = (
        (route + 1).bfloat16() / 4)
    inputs['post_mix'].copy_(((route + 1).float() / 8).view(1, 4, 1))
    if inputs['shifted_prev_mix'] is not None:
        inputs['shifted_prev_mix'].copy_(((4 - route).float() / 8).view(1, 4, 1))
    inputs['comb_res_mix'].copy_(torch.arange(16, device='cuda').view(1, 4, 4).float() / 16)
    n = torch.arange(24, device='cuda')[:, None]
    k = torch.arange(4 * hidden, device='cuda')[None, :]
    # Exact TF32 weights isolate row, route and K-lane mapping from conversion error.
    inputs['fn'].copy_((((n + 1) * (k % 17 + 1) + k // 64 % 13) % 31 - 15).float() / 256)
    inputs['mix_scales'].fill_(0.125)
    inputs['mix_bases'].zero_()
    inputs['rmsnorm_weight'].fill_(1)
    expected = mhc_reference(**inputs)
    deep_gemm.mega_mhc(**inputs, **outputs)
    metrics = check_correctness(logical_outputs(outputs), expected, ('layout', mode, tokens, hidden))
    assert_bitwise_equal(outputs['new_residual'], expected['new_residual'], 'structured residual')
    for name in ('new_prev_mix', 'new_post_mix', 'new_comb_res_mix'):
        if outputs[name] is not None:
            torch.testing.assert_close(outputs[name], expected[name], rtol=2e-5, atol=2e-6)
    return metrics


def run_bf16_baseline(inputs, outputs):
    bf16_outputs = {k: v for k, v in outputs.items() if k not in ('y_int8', 'y_int8_sf')}
    if 'y_bf16' not in bf16_outputs:
        bf16_outputs['y_bf16'] = torch.empty_like(inputs['x'])
    deep_gemm.mega_mhc(**inputs, **bf16_outputs)
    return bf16_outputs


@torch.no_grad()
def check(tokens, hidden=5120, repeats=30, num_sinkhorn_iters=20, seed=2026,
          benchmark=False, check_accuracy=True, sf_layout='bf16', shared_sf_block_m=224,
          store_bf16=True, mode='shifted', shared_expert=False):
    inputs, outputs, duplicates = make_case(
        tokens, hidden, seed, num_sinkhorn_iters, sf_layout, shared_sf_block_m, store_bf16, mode)
    idx = None
    if check_accuracy and tokens > 32768:
        rows = (
            *range(0, 32), *range(32760, 32784), *range(52424, 52440),
            *(range(100000, 100032) if tokens > 100032 else ()),
            *range(tokens - 33, tokens), *duplicates,
        )
        idx = torch.tensor(sorted(r for r in set(rows) if 0 <= r < tokens), device='cuda', dtype=torch.long)

    def slice_rows(mapping):
        if idx is None:
            return mapping
        return {
            k: (v[idx].contiguous() if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.size(0) == tokens else v)
            for k, v in mapping.items()
        }

    reference_inputs = {k: v for k, v in inputs.items() if k != 'shared_sf_block_m'}
    if shared_expert:
        generator = torch.Generator(device='cuda').manual_seed(seed + 1)
        shared = torch.empty_like(inputs['x']).normal_(generator=generator)
        if duplicates:
            shared[list(duplicates)] = shared[0].clone()
        inputs['shared_expert'] = shared
        if check_accuracy:
            reference_inputs['x'] = inputs['x'] + shared
    expected = mhc_reference(**slice_rows(reference_inputs), sf_layout=sf_layout) if check_accuracy else None
    deep_gemm.mega_mhc(**inputs, **outputs)
    torch.cuda.synchronize()
    if not check_accuracy:
        if os.environ.get('HGGC_WARM_UP') and sf_layout not in ('bf16', 'int8') and store_bf16:
            quant_only = {k: v for k, v in outputs.items() if k != 'y_bf16'}
            deep_gemm.mega_mhc(**inputs, **quant_only)
        if sf_layout == 'int8' and (os.environ.get('HGGC_WARM_UP') or deep_gemm.get_compile_mode() == 1):
            run_bf16_baseline(inputs, outputs)
        print('Passed without acc_check', flush=True)
        if benchmark:
            benchmark_case(inputs, outputs)
        return
    if idx is not None:
        assert torch.isfinite(outputs['new_residual']).all()
        if outputs.get('y_bf16') is not None:
            assert torch.isfinite(outputs['y_bf16']).all()
    actual_full = logical_outputs(outputs, shared_sf_block_m)
    actual = slice_rows(actual_full)
    reference_outputs = {k: v for k, v in actual.items() if k not in ('y_int8', 'y_int8_sf')}
    result = check_correctness(reference_outputs, expected, (mode, sf_layout, tokens, hidden))
    if sf_layout in ('token', 'token_fp4') and store_bf16:
        fp8, sf = fp8_reference(actual['y_bf16'], per_token=True)
        fp8_diff = (actual['y_fp8'].view(torch.uint8).int() - fp8.view(torch.uint8).int()).abs()
        assert int(fp8_diff.max().item()) <= 1, f'Per-token FP8 max ULP diff {int(fp8_diff.max().item())}'
        assert float(calc_diff(actual['y_fp8'], fp8)) < 1e-6, 'Per-token FP8 rounding'
        assert_bitwise_equal(actual['y_token_sf'], sf, 'Per-token scale')
    if sf_layout in ('fp4', 'token_fp4', 'col_fp4', 'extra_fp4'):
        if store_bf16:
            fp4, fp4_sf = mxfp4_reference(actual['y_bf16'])
        else:
            ref_out = dict(outputs, y_bf16=torch.empty_like(inputs['x']))
            deep_gemm.mega_mhc(**inputs, **ref_out)
            ref_y = ref_out['y_bf16'] if idx is None else ref_out['y_bf16'][idx].contiguous()
            fp4, fp4_sf = mxfp4_reference(ref_y)
            del ref_out, ref_y
        assert_bitwise_equal(actual['y_fp4'], fp4, 'MXFP4 packed values')
        assert_bitwise_equal(actual['y_fp4_sf'], fp4_sf, 'MXFP4 UE8M0 scales')
        fp4_u16_out = dict(outputs, y_fp4_sf=torch.empty((tokens, hidden // 64), dtype=torch.uint16, device='cuda'))
        deep_gemm.mega_mhc(**inputs, **fp4_u16_out)
        u16_sf = fp4_u16_out['y_fp4_sf'].view(torch.uint8)
        if idx is not None:
            u16_sf = u16_sf[idx].contiguous()
        assert_bitwise_equal(u16_sf, fp4_sf, 'MXFP4 uint16 scales')
        del fp4_u16_out, u16_sf
    saved = {name: value.clone() for name, value in actual.items()}
    for _ in range(min(repeats, 1) if idx is not None else repeats):
        deep_gemm.mega_mhc(**inputs, **outputs)
        for name, value in slice_rows(logical_outputs(outputs, shared_sf_block_m)).items():
            assert_bitwise_equal(value, saved[name], f'Deterministic invocation: {name}')
    for name, value in actual_full.items():
        for token_idx in duplicates:
            assert_bitwise_equal(value[token_idx], value[0], f'{name}, token={token_idx}')
    if sf_layout != 'bf16' and store_bf16:
        quant_only = {k: v for k, v in outputs.items() if k != 'y_bf16'}
        for k, v in quant_only.items():
            if isinstance(v, torch.Tensor):
                if k == 'y_shared_sf':
                    v.as_strided((v.stride(1), v.size(1)), v.stride()).zero_()
                elif v.dtype == torch.float8_e4m3fn:
                    v.view(torch.uint8).zero_()
                elif k == 'y_int8':
                    v.fill_(-128)
                elif k == 'y_int8_sf':
                    v.fill_(float('nan'))
                else:
                    v.zero_()
        deep_gemm.mega_mhc(**inputs, **quant_only)
        for name, value in slice_rows(logical_outputs(quant_only, shared_sf_block_m)).items():
            assert_bitwise_equal(value, saved[name], f'Quant-only ({sf_layout}): {name}')
    if sf_layout == 'int8':
        bf16_outputs = slice_rows(run_bf16_baseline(inputs, outputs))
        for name in reference_outputs:
            assert_bitwise_equal(bf16_outputs[name], saved[name], f'INT8 fusion preserves {name}')
        payload, scale = int8_reference(bf16_outputs['y_bf16'].cpu())
        assert_bitwise_equal(saved['y_int8'].cpu(), payload, 'Per-token INT8 rounding')
        assert_bitwise_equal(saved['y_int8_sf'].cpu(), scale, 'Per-token INT8 scale')
        result.update(y_int8=dict(bitwise_equal=True), y_int8_sf=dict(bitwise_equal=True))
    print(json.dumps(dict(
        tokens=tokens, hidden=hidden, shifted=mode == 'shifted',
        num_sinkhorn_iters=num_sinkhorn_iters, sf_layout=sf_layout,
        store_bf16=bool(store_bf16), outputs=result,
    )), flush=True)
    if benchmark:
        benchmark_case(inputs, outputs)
    if idx is not None:
        del inputs, outputs, actual_full, actual, saved, expected
        torch.cuda.empty_cache()
    return result


def check_per_token_fp8_boundaries(hidden=5120):
    floor_scale = torch.tensor([1e-10], dtype=torch.float32, device='cuda') * (1.0 / 448.0)
    for sf_layout in ('token', 'token_fp4'):
        for tokens in (32, 64, 128):
            inputs, outputs, _ = make_case(tokens=tokens, hidden=hidden, sf_layout=sf_layout, mode='shifted')
            # Row 0: exact zero input -> zero y_bf16, zero y_fp8, exact floor scale (1e-10 / 448).
            inputs['x'][0].zero_()
            inputs['residual'][0].zero_()
            # Row 1: tiny nonzero input whose y_bf16 amax stays strictly below 1e-10 -> floor scale.
            inputs['x'][1].zero_()
            inputs['residual'][1].zero_()
            inputs['residual'][1, 0, 0] = torch.tensor(1e-14, dtype=torch.bfloat16, device='cuda')
            # Row 2: small input above the 1e-10 floor -> dynamic per-token scale.
            inputs['x'][2].zero_()
            inputs['residual'][2].zero_()
            inputs['residual'][2, 0, 0] = torch.tensor(1e-8, dtype=torch.bfloat16, device='cuda')

            deep_gemm.mega_mhc(**inputs, **outputs)
            torch.cuda.synchronize()
            y_bf16 = outputs['y_bf16']
            y_fp8 = outputs['y_fp8']
            y_sf = outputs['y_token_sf']
            assert float(y_bf16[0].abs().max().item()) == 0.0
            assert 0.0 < float(y_bf16[1].abs().max().item()) < 1e-10
            assert float(y_bf16[2].abs().max().item()) > 1e-10
            assert int((y_fp8[0].view(torch.uint8) != 0).sum().item()) == 0
            assert_bitwise_equal(y_sf[0], floor_scale, f'Zero-row scale ({sf_layout}, M={tokens})')
            assert_bitwise_equal(y_sf[1], floor_scale, f'Sub-floor scale ({sf_layout}, M={tokens})')
            ref_fp8, ref_sf = fp8_reference(y_bf16, per_token=True)
            assert_bitwise_equal(y_sf, ref_sf, f'Boundary scales ({sf_layout}, M={tokens})')
            assert_bitwise_equal(y_fp8, ref_fp8, f'Boundary FP8 ({sf_layout}, M={tokens})')


@torch.no_grad()
def _make_identity_norm_int8_case(weights, tokens=2, hidden=5120, mode='shifted', store_bf16=True):
    inputs, outputs, _ = make_case(tokens, hidden, sf_layout='int8', store_bf16=store_bf16, mode=mode)
    inputs['x'].fill_(1.0)
    inputs['residual'].zero_()
    inputs['post_mix'].zero_()
    inputs['post_mix'][:, 0, 0] = 1.0
    inputs['comb_res_mix'].zero_()
    if mode == 'shifted':
        inputs['shifted_prev_mix'].zero_()
        inputs['shifted_prev_mix'][:, 0, 0] = 1.0
    else:
        inputs['fn'].zero_()
        inputs['mix_scales'].zero_()
        inputs['mix_bases'].zero_()
        inputs['hc_pre_eps'] = 0.0
    inputs['rmsnorm_eps'] = 1e-12
    inputs['rmsnorm_scale'] = 1.0
    inputs['rmsnorm_weight'].zero_()
    inputs['rmsnorm_weight'][:len(weights)] = torch.tensor(weights, dtype=torch.bfloat16, device='cuda')
    return inputs, outputs


@torch.no_grad()
def check_int8_boundaries():
    if torch.cuda.get_device_capability() != (8, 0):
        return
    # Zero row + overflowing 127/amax multiplier preserving ratios [127, -127, 32, -32, 0].
    row_vals = [2.0 ** -124, -(2.0 ** -124), 2.0 ** -126, -(2.0 ** -126), 0.0]
    inputs, outputs = _make_identity_norm_int8_case(row_vals, tokens=2)
    inputs['x'][0].zero_()
    deep_gemm.mega_mhc(**inputs, **outputs)
    values = outputs['y_bf16'].cpu()
    assert values[0].count_nonzero() == 0
    assert 0 < values[1].abs().max().float() < 127.0 / torch.finfo(torch.float32).max
    payload, scale = int8_reference(values)
    assert payload[1, :5].tolist() == [127, -127, 32, -32, 0]
    assert_bitwise_equal(outputs['y_int8'].cpu(), payload, 'Overflowing INT8 multiplier')
    assert_bitwise_equal(outputs['y_int8_sf'].cpu(), scale, 'Subnormal INT8 scale')
    # Smallest BF16 subnormal 2^-133.
    sub_inputs, sub_outputs = _make_identity_norm_int8_case([2.0 ** -133, -(2.0 ** -133)], tokens=1)
    deep_gemm.mega_mhc(**sub_inputs, **sub_outputs)
    sub_values = sub_outputs['y_bf16'].cpu()
    assert float(sub_values[0, 0]) == 2.0 ** -133
    sub_payload, sub_scale = int8_reference(sub_values)
    assert sub_payload[0, :3].tolist() == [127, -127, 0]
    assert_bitwise_equal(sub_outputs['y_int8'].cpu(), sub_payload, 'Subnormal BF16 INT8 payload')
    assert_bitwise_equal(sub_outputs['y_int8_sf'].cpu(), sub_scale, 'Subnormal BF16 INT8 scale')
    # Positive & negative nearest-even ties at amax=127 (shifted + normal).
    tie_vals = [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 126.5, -126.5, 0.0]
    expected_ties = [127, -127, 0, 0, 2, -2, 2, -2, 126, -126, 0]
    for mode, hidden in (('shifted', 5120), ('normal', 4096)):
        inputs, outputs = _make_identity_norm_int8_case(tie_vals, tokens=2, hidden=hidden, mode=mode)
        deep_gemm.mega_mhc(**inputs, **outputs)
        q, sf = int8_reference(outputs['y_bf16'].cpu())
        assert q[0, :len(expected_ties)].tolist() == expected_ties, (mode, q[0, :len(expected_ties)].tolist())
        assert_bitwise_equal(outputs['y_int8'].cpu(), q, f'INT8 nearest-even ties ({mode})')
        assert_bitwise_equal(outputs['y_int8_sf'].cpu(), sf, f'INT8 tie scale ({mode})')
    # Independent 127/amax division vs 1/(amax/127): amax=11, +-5.5 must round to +-64 (not +-63).
    div_vals = [11.0, -11.0, 5.5, -5.5, 0.0]
    div_inputs, div_outputs = _make_identity_norm_int8_case(div_vals, tokens=1, hidden=5120, mode='shifted')
    deep_gemm.mega_mhc(**div_inputs, **div_outputs)
    assert div_outputs['y_int8'][0, :5].cpu().tolist() == [127, -127, 64, -64, 0]
    # Downstream int8_gemm_nt consumption with mega_mhc INT8-only outputs (shifted & normal).
    for mode, hidden in (('shifted', 5120), ('normal', 4096)):
        tokens, n = 65, 256
        inputs, outputs, _ = make_case(tokens, hidden, sf_layout='int8', store_bf16=False, mode=mode)
        deep_gemm.mega_mhc(**inputs, **outputs)
        gen = torch.Generator(device='cuda').manual_seed(77)
        w_bf16 = torch.randn((n, hidden), dtype=torch.bfloat16, device='cuda', generator=gen)
        w_int8, w_sf = int8_reference(w_bf16)
        out = torch.empty((tokens, n), dtype=torch.bfloat16, device='cuda')
        deep_gemm.int8_gemm_nt((outputs['y_int8'], outputs['y_int8_sf']), (w_int8, w_sf), out)
        ref = (outputs['y_int8'].float() * outputs['y_int8_sf']) @ (w_int8.float() * w_sf).mT
        diff = float(calc_diff(out, ref.bfloat16()))
        assert diff < 5e-5, f'Downstream int8_gemm_nt ({mode}): {diff=}'


@torch.no_grad()
def check_int8_graph(mode='shifted', hidden=None):
    if torch.cuda.get_device_capability() != (8, 0):
        return
    if hidden is None:
        hidden = 4096 if mode == 'normal' else 5120
    tokens = 129 if mode == 'normal' else 37
    for store_bf16 in (False, True):
        inputs, outputs, _ = make_case(tokens, hidden, sf_layout='int8', store_bf16=store_bf16, mode=mode)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            deep_gemm.mega_mhc(**inputs, **outputs)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            deep_gemm.mega_mhc(**inputs, **outputs)
        for seed in (2027, 2028):
            updated, _, _ = make_case(tokens, hidden, seed=seed, sf_layout='int8', store_bf16=store_bf16, mode=mode)
            for name, value in inputs.items():
                if isinstance(value, torch.Tensor):
                    value.copy_(updated[name])
            outputs['y_int8'].fill_(-128)
            outputs['y_int8_sf'].fill_(float('nan'))
            if store_bf16:
                outputs['y_bf16'].zero_()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            saved_bf16 = outputs['y_bf16'].clone() if store_bf16 else None
            bf16_out = run_bf16_baseline(inputs, outputs)
            if store_bf16:
                assert_bitwise_equal(saved_bf16, bf16_out['y_bf16'], f'INT8 graph BF16 ({mode}, seed={seed})')
            ref_q, ref_sf = int8_reference(bf16_out['y_bf16'].cpu())
            assert_bitwise_equal(outputs['y_int8'].cpu(), ref_q, f'INT8 graph payload ({mode}, bf16={store_bf16}, seed={seed})')
            assert_bitwise_equal(outputs['y_int8_sf'].cpu(), ref_sf, f'INT8 graph scale ({mode}, bf16={store_bf16}, seed={seed})')


@torch.no_grad()
def check_int8_nan_rows(mode, hidden):
    inputs, outputs, _ = make_case(2, hidden, mode=mode, sf_layout='int8', store_bf16=False)
    inputs['x'][0].fill_(float('nan'))
    inputs['rmsnorm_weight'][-1] = float('nan')
    values = run_bf16_baseline(inputs, outputs)['y_bf16'].cpu()
    assert values.isnan().sum(dim=1).tolist() == [hidden, 1]
    payload, scale = int8_reference(values)
    outputs['y_int8'].fill_(-128)
    outputs['y_int8_sf'].zero_()
    deep_gemm.mega_mhc(**inputs, **outputs)
    assert_bitwise_equal(outputs['y_int8'].cpu(), payload, 'NaN row INT8 payload')
    torch.testing.assert_close(outputs['y_int8_sf'].cpu(), scale, rtol=0, atol=0, equal_nan=True)


@torch.no_grad()
def test_shared_expert_graph(tokens_list=(1, 4, 8, 16, 24, 32, 48, 63, 64, 65, 80, 81, 96, 97, 128, 144,
                                          192, 255, 256, 257, 384, 512, 1024, 2047, 2048, 2049, 4096, 32769, 65536),
                             layouts=('bf16', 'col', 'token', 'token_fp4'), store_bf16=True):
    if torch.cuda.get_device_capability() != (8, 9):
        return
    assert deep_gemm._C.mega_mhc_supports_shared_expert
    assert deep_gemm._C.mega_mhc_supports_shared_expert_256
    generator = torch.Generator(device='cuda').manual_seed(2027)

    def run_case(tokens, layout):
        inputs, fused, _ = make_case(tokens=tokens, sf_layout=layout, store_bf16=store_bf16)
        _, reference, _ = make_case(tokens=tokens, sf_layout=layout, store_bf16=store_bf16)
        x = inputs['x']
        shared = torch.empty_like(x).normal_(generator=generator)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            deep_gemm.mega_mhc(**inputs, shared_expert=shared, **fused)
        torch.cuda.current_stream().wait_stream(stream)

        def compare(step):
            # Use the original API with an explicit BF16 addition for every output.
            deep_gemm.mega_mhc(**dict(inputs, x=x + shared), **reference)
            block_m = inputs.get('shared_sf_block_m', 0)
            actual = logical_outputs(fused, block_m)
            for name, expected in logical_outputs(reference, block_m).items():
                label = f'shared add {tokens=} {layout=} {step=} {name}'
                # The 64K residual alone exceeds 2 GiB; compare every row in bounded chunks.
                for start in range(0, tokens, 16384):
                    rows = slice(start, start + 16384)
                    assert torch.isfinite(expected[rows].float()).all(), label
                    assert_bitwise_equal(actual[name][rows], expected[rows], f'{label} {start=}')

        compare('eager')
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            deep_gemm.mega_mhc(**inputs, shared_expert=shared, **fused)
        for sign in (-1, 1):
            shared.normal_(generator=generator)
            inputs['residual'][0, :, :4] = 0
            inputs['post_mix'][0] = 1
            x[0, :4] = sign
            shared[0, :4] = x.new_tensor([2**-8, 3 * 2**-8, -sign, -2**-8])
            graph.replay()
            compare(f'replay {sign}')

    for tokens in tokens_list:
        for layout in layouts:
            run_case(tokens, layout)


@torch.no_grad()
def check_fp8_fp4_dump_replay(tokens=4096, hidden=5120):
    run_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_deep_gemm.py')
    test_dir = os.path.dirname(os.path.abspath(__file__))
    for layout in ('col_fp4', 'extra_fp4'):
        dump_code = (
            'import torch, deep_gemm\n'
            f'from test_mega_mhc import make_case\n'
            f'inputs, outputs, _ = make_case(tokens={tokens}, hidden={hidden}, sf_layout={layout!r}, store_bf16=False, mode="shifted")\n'
            'deep_gemm.mega_mhc(**inputs, **outputs)\n'
            'torch.cuda.synchronize()\n'
        )
        env = dict(os.environ, PPU_LIB_SHOW_PARAMS='1', show_log='1')
        env['PYTHONPATH'] = f"{test_dir}:{env.get('PYTHONPATH', '')}"
        res = subprocess.run([sys.executable, '-c', dump_code], env=env, capture_output=True, text=True, check=True)
        combined = res.stdout + '\n' + res.stderr
        m = re.search(r'--format=(MegaMhc,[^\s]+)', combined)
        assert m, f'Missing HGTX dump for {layout}:\n{combined}'
        fmt = m.group(1)
        assert f'sf_layout:{layout}' in fmt and 'store_bf16:0' in fmt, fmt
        if layout == 'extra_fp4':
            assert 'shared_sf_block_m:224' in fmt, fmt
        orig_kernels = re.findall(r'\[MegaMhc\] kernel:(\S+)', combined)
        assert orig_kernels and 'ppu0015_mega_mhc_large_tsm' not in orig_kernels, orig_kernels

        replay = subprocess.run(
            [sys.executable, run_script, f'--format={fmt}', '--ref_backend=device'],
            env=dict(os.environ, show_log='1'),
            capture_output=True, text=True, check=True,
        )
        replay_out = replay.stdout + '\n' + replay.stderr
        replay_kernels = re.findall(r'\[MegaMhc\] kernel:(\S+)', replay_out)
        assert set(orig_kernels).issubset(set(replay_kernels)), (orig_kernels, replay_kernels)
        assert 'ppu0015_mega_mhc_large_tsm' not in replay_kernels, replay_kernels


@torch.no_grad()
def check_non_cooperative_fallback():
    test_dir = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory(prefix='dg_mhc_nocoop_') as cache_dir:
        code = (
            'from test_mega_mhc import check, test_shared_expert_graph\n'
            'check(288, repeats=1, sf_layout="token_fp4", store_bf16=False)\n'
            'check(4096, repeats=1, sf_layout="token_fp4", store_bf16=True)\n'
            'test_shared_expert_graph((48, 256, 288, 4096), ("token_fp4",), store_bf16=False)\n'
        )
        env = dict(
            os.environ,
            DG_MEGA_MHC_DISABLE_COOP='1',
            DG_JIT_CACHE_DIR=cache_dir,
            DG_JIT_PRINT_COMPILER_COMMAND='1',
            show_log='1',
        )
        env['PYTHONPATH'] = f"{test_dir}:{env.get('PYTHONPATH', '')}"
        res = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=True)
        combined = res.stdout + '\n' + res.stderr
        assert 'ppu0015_mega_mhc_large_tsm' not in combined, (
            f'Unexpected large_tsm JIT/launch when cooperative launch is disabled:\n{combined}'
        )
        for kernel in ('ppu0015_mega_mhc_single_shared_add', 'ppu0015_mega_mhc_prefill_main_shared_add'):
            assert f'[MegaMhc] kernel:{kernel} ' in combined, combined


@torch.no_grad()
def check_jit_cache_keys():
    test_dir = os.path.dirname(os.path.abspath(__file__))

    def run_seq(tokens_seq, cache_dir, lib_root=None, shared_first=False):
        init_line = f'deep_gemm._C.init({lib_root!r}, deep_gemm.PPU_HOME)\n' if lib_root else ''
        code = (
            'import torch, deep_gemm\n'
            f'{init_line}'
            'deep_gemm.set_compile_mode(1)\n'
            'from test_mega_mhc import make_case\n'
            f'for m in {tuple(tokens_seq)!r}:\n'
            '    inp, out, _ = make_case(tokens=m, hidden=5120, sf_layout="token_fp4", store_bf16=True, mode="shifted")\n'
            f'    for shared in {(shared_first, not shared_first)!r}:\n'
            '        deep_gemm.mega_mhc(**inp, **out, shared_expert=torch.zeros_like(inp["x"]) if shared else None)\n'
        )
        env = dict(os.environ, DG_JIT_CACHE_DIR=cache_dir, DG_JIT_PRINT_COMPILER_COMMAND='1', show_log='1')
        env['PYTHONPATH'] = f"{test_dir}:{env.get('PYTHONPATH', '')}"
        res = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=True)
        out = res.stdout + '\n' + res.stderr
        # A failed residency check still compiles large_tsm but selects the fallback.
        if deep_gemm.get_num_sms() == 39:
            for suffix in ('', '_shared_add'):
                assert f'[MegaMhc] kernel:ppu0015_mega_mhc_large_tsm{suffix} path:large_tsm' in out, out
        compiled = [line for line in out.splitlines() if 'Running HGCC command:' in line]
        keys = {}
        for root, _, files in os.walk(cache_dir):
            if 'kernel.cu' in files:
                src = open(os.path.join(root, 'kernel.cu')).read()
                m_hash = re.search(r"// Includes' hash value: ([0-9a-f]+)", src)
                m_name = re.search(r'void\s+(ppu0015_mega_mhc\w*)\s*\(', src)
                if m_hash and m_name:
                    keys[m_name.group(1)] = (os.path.basename(root), m_hash.group(1))
        return keys, compiled

    with tempfile.TemporaryDirectory(prefix='dg_mhc_keys_a_') as cache_a, \
         tempfile.TemporaryDirectory(prefix='dg_mhc_keys_b_') as cache_b, \
         tempfile.TemporaryDirectory(prefix='dg_mhc_keys_mod_') as cache_mod, \
         tempfile.TemporaryDirectory(prefix='dg_mhc_root_') as tmp_root:
        # Order A: Decode (M=48) -> FnBf16 + Large TSM (M=8192)
        keys_a, _ = run_seq((48, 8192), cache_a)
        for name in ('ppu0015_mega_mhc_decode', 'ppu0015_mega_mhc_fn_bf16', 'ppu0015_mega_mhc_large_tsm'):
            assert name in keys_a, keys_a
        for name in ('ppu0015_mega_mhc_decode', 'ppu0015_mega_mhc_large_tsm'):
            assert keys_a[name][0] != keys_a[name + '_shared_add'][0], keys_a
        assert len({keys_a[n][1] for n in ('ppu0015_mega_mhc_decode', 'ppu0015_mega_mhc_fn_bf16', 'ppu0015_mega_mhc_large_tsm')}) == 3, keys_a

        # Order B: reversed order must produce identical keys and 0 recompiles on shared cache
        keys_b, _ = run_seq((8192, 48), cache_b, shared_first=True)
        assert keys_b == keys_a, (keys_a, keys_b)
        _, compiled_reuse = run_seq((8192, 48), cache_a, shared_first=True)
        assert len(compiled_reuse) == 0, f'Expected full cache reuse across launch orders, got: {compiled_reuse}'

        # Editing only ppu0015_mega_mhc_large_tsm.cuh must invalidate Large TSM key while leaving Decode/FnBf16 intact
        src_inc = os.path.join(os.path.dirname(os.path.abspath(deep_gemm.__file__)), 'include')
        dst_inc = os.path.join(tmp_root, 'include')
        shutil.copytree(src_inc, dst_inc, symlinks=True)
        lt_hdr = os.path.join(dst_inc, 'deep_gemm', 'impls', 'ppu0015_mega_mhc_large_tsm.cuh')
        with open(lt_hdr, 'a') as f:
            f.write('\n// cache invalidation test probe\n')
        keys_mod, _ = run_seq((48, 8192), cache_mod, lib_root=tmp_root)
        assert keys_mod['ppu0015_mega_mhc_decode'] == keys_a['ppu0015_mega_mhc_decode'], (keys_a, keys_mod)
        assert keys_mod['ppu0015_mega_mhc_fn_bf16'] == keys_a['ppu0015_mega_mhc_fn_bf16'], (keys_a, keys_mod)
        assert keys_mod['ppu0015_mega_mhc_large_tsm'] != keys_a['ppu0015_mega_mhc_large_tsm'], (keys_a, keys_mod)
        assert keys_mod['ppu0015_mega_mhc_decode_shared_add'] == keys_a['ppu0015_mega_mhc_decode_shared_add']
        assert keys_mod['ppu0015_mega_mhc_large_tsm_shared_add'] != keys_a['ppu0015_mega_mhc_large_tsm_shared_add']


def test_mega_mhc(benchmark=False, sf_layout=None, store_bf16=True, mode=None):
    arch = torch.cuda.get_device_capability()
    if mode in (None, 'shifted') and sf_layout in (None, 'bf16'):
        check_interface()
        check_graph()
        check_layout(65)
    if mode in (None, 'shifted') and sf_layout is None and arch != (8, 0):
        # Run the full shared-add matrix separately via test_shared_expert_graph().
        test_shared_expert_graph((65, 81, 97, 2048), ('token_fp4',))
        test_shared_expert_graph((255, 256, 257), ('token', 'token_fp4'))
        test_shared_expert_graph((4096,), ('col',))
        check_fp8_fp4_dump_replay()
        check_non_cooperative_fallback()
        check_jit_cache_keys()
    if mode in (None, 'shifted') and sf_layout in (None, 'token', 'token_fp4') and arch != (8, 0):
        check_per_token_fp8_boundaries()
    supported_layouts = ('bf16', 'int8') if arch == (8, 0) else ('bf16', 'col', 'extra', 'token', 'fp4', 'token_fp4')
    layouts = (sf_layout,) if sf_layout else supported_layouts
    if mode in (None, 'shifted'):
        if 'int8' in layouts:
            check_int8_nan_rows('shifted', 5120)
            check_int8_boundaries()
            check_int8_graph('shifted', 5120)
        for layout in layouts:
            shifted_tokens = (1, 16, 47, 48, 64, 65, 80, 95, 96, 153, 200, 257, 288, 512, 520, 529, 624, 1016, 1024, 1025, 1248,
                              3834, 4095, 4096, 5334, 8192, 8193, 9984, 10321, 32768)
            if arch != (8, 0):
                shifted_tokens += (65536, 65537) + ((131072,) if layout == 'token_fp4' else ())
            for tokens in shifted_tokens:
                check(tokens, benchmark=benchmark, sf_layout=layout, store_bf16=store_bf16)
    if mode in (None, 'normal') and arch in ((8, 0), (8, 9)):
        if 'int8' in layouts:
            check_int8_nan_rows('normal', 4096)
            check_int8_graph('normal', 4096)
        if sf_layout in (None, 'bf16'):
            check_graph(mode='normal')
        for layout in layouts:
            for hidden in (4096, 7168):
                normal_tokens = (1, 64, 65, 200, 624, 1024, 1025, 4096, 8192, 32768)
                if arch != (8, 0):
                    normal_tokens += (65536, 65537)
                for tokens in normal_tokens:
                    check(tokens, hidden, benchmark=benchmark,
                          sf_layout=layout, store_bf16=store_bf16, mode='normal')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokens', type=int, help='Run one token count instead of the full suite')
    parser.add_argument('--mode', choices=('shifted', 'normal'))
    parser.add_argument('--hidden', type=int, choices=(4096, 5120, 7168))
    parser.add_argument('--sinkhorn-iters', type=int)
    parser.add_argument('--sf-layout', choices=('bf16', 'col', 'extra', 'token', 'fp4', 'token_fp4', 'col_fp4', 'extra_fp4', 'int8'))
    parser.add_argument('--store-bf16', type=int, choices=(0, 1), default=1)
    parser.add_argument('--benchmark', action='store_true', help='Run the shared kernel benchmark after correctness checks')
    args = parser.parse_args()
    if args.tokens is None and (args.hidden is not None or args.sinkhorn_iters is not None):
        parser.error('Case options require --tokens')
    if not args.store_bf16 and args.sf_layout in (None, 'bf16'):
        parser.error('--store-bf16=0 requires a quantized --sf-layout')
    print('device', torch.cuda.get_device_name(), 'visible', torch.cuda.device_count(), flush=True)
    if args.tokens is None:
        test_mega_mhc(benchmark=args.benchmark, sf_layout=args.sf_layout, store_bf16=args.store_bf16, mode=args.mode)
    else:
        mode = args.mode or 'shifted'
        hidden = args.hidden or (4096 if mode == 'normal' else 5120)
        iterations = args.sinkhorn_iters if args.sinkhorn_iters is not None else 20
        check(args.tokens, hidden, num_sinkhorn_iters=iterations, benchmark=args.benchmark,
              sf_layout=args.sf_layout or 'bf16', store_bf16=args.store_bf16, mode=mode)
