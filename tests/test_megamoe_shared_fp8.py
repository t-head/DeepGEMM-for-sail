"""FP4 routed + FP8 channelwise shared validation.

    torchrun --standalone --nproc-per-node=4 tests/test_megamoe_shared_fp8.py

Shared weights use FP32 [N,1] scales and are interleaved once by the public
weight transform. The reference independently reconstructs both GEMMs.
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
import deep_gemm as dg
from test_mega_moe import (CASES, FP4_DECODE_CASES, _process_group, _make_weights, _make_routes,
                          _reference_mega_moe, _reference_activation, _check_mega_moe,
                          _capture_pipeline, calc_diff)


def quantize(x):
    sf = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.
    return (x.float() / sf).clamp(-448, 448).to(torch.float8_e4m3fn), sf


def dequant(pair):
    return pair[0].float() * pair[1]


def shared_reference(case, x, w1, w2):
    inp = dequant(quantize(x))
    activated = _reference_activation(inp @ dequant(w1).T, case).bfloat16()
    return (dequant(quantize(activated)) @ dequant(w2).T).bfloat16()


def main():
    parser = argparse.ArgumentParser()
    cases = {c.name: c for c in (*CASES, *FP4_DECODE_CASES)}
    parser.add_argument('--case', choices=cases, default='smoke_swiglu')
    parser.add_argument('--tokens', type=int, default=33)
    parser.add_argument('--shared', type=int, default=1)
    parser.add_argument('--invalid-routes', action='store_true')
    args = parser.parse_args()
    if args.tokens < 0 or args.shared < 0:
        parser.error('--tokens and --shared must be nonnegative')
    with _process_group() as group:
        case = replace(cases[args.case],
                       capacity=max(16, args.tokens), worlds=(1, 2, 4, 8, 16, 32, 64), routing='random')
        if case.experts % dist.get_world_size():
            parser.error('the number of experts must be divisible by EP')
        case.require_world()
        rank, world = dist.get_rank(), dist.get_world_size()
        rng = torch.Generator(device='cuda').manual_seed(20261016 + rank)
        x = torch.randn(args.tokens, case.hidden, device='cuda', dtype=torch.bfloat16, generator=rng) * .5
        ids = _make_routes(case, len(x), rng)
        if args.invalid_routes: ids.fill_(-1)
        weights = torch.rand(len(x), case.topk, device='cuda', generator=rng).softmax(-1)
        raw1 = _make_weights(case.experts // world, 2*case.intermediate, case.hidden, .5, rng)
        raw2 = _make_weights(case.experts // world, case.hidden, case.intermediate, .125, rng)
        w1, w2 = dg.transform_weights_for_mega_moe(raw1, raw2)
        s1 = s2 = None
        if args.shared:
            width = case.intermediate * args.shared
            sr1 = quantize(torch.randn(2*width, case.hidden, device='cuda', generator=rng) * .5)
            sr2 = quantize(torch.randn(case.hidden, width, device='cuda', generator=rng) * .125)
            s1, s2 = dg.transform_weights_for_mega_moe(sr1, sr2)
        b = dg.SymmBuffer(group, case.experts, case.capacity, case.topk, case.hidden,
                          case.intermediate, num_shared_experts=args.shared)
        y = torch.empty_like(x)
        def compute():
            dg.fp4_fp4_mega_moe(y=y, l1_weights=w1, l2_weights=w2, sym_buffer=b,
                shared_l1_weights=s1, shared_l2_weights=s2,
                activation=case.activation, activation_clamp=case.clamp,
                situ_beta=case.situ_beta if case.activation=='situ' else 4.,
                situ_linear_beta=case.situ_linear_beta if case.activation=='situ' else 25.,
                activation_alpha=case.activation_alpha)
            return y

        def run():
            dg.mega_moe_pre_dispatch(x, ids, weights, b.x, b.x_sf, b.topk_idx, b.topk_weights,
                num_tokens=len(x), shared_x_sf=b.shared_l1_acts_sf if args.shared else None)
            return compute()

        def reference(checked):
            routed = _reference_mega_moe(case, x, ids, weights, raw1, raw2, len(x), checked,
                                         round_combined_output=not args.shared)
            if not args.shared: return routed
            return (routed + shared_reference(case, x[:checked], sr1, sr2).float()).bfloat16()
        try:
            report = _check_mega_moe(case, x, len(x), run, reference, workspace=b,
                                     edge_cases=not args.shared and not args.invalid_routes and len(x)>0,
                                     routing_ids=ids, routing_weights=weights)
            if args.shared and len(x):
                # Masking routed work must retain the shared contribution.
                graph, replayed = _capture_pipeline(run)
                saved_x, saved_ids, saved_weights = x.clone(), ids.clone(), weights.clone()
                diffs = []
                for mode in ('changed_input', 'masked_routes', 'zero_weights', 'restored'):
                    x.copy_(saved_x); ids.copy_(saved_ids); weights.copy_(saved_weights)
                    if mode == 'changed_input': x.mul_(.75)
                    if mode == 'masked_routes': ids.fill_(-1)
                    if mode == 'zero_weights': weights.zero_()
                    graph.replay(); torch.cuda.synchronize()
                    expected = reference(len(x))
                    diff = torch.tensor(float(calc_diff(replayed, expected)), device='cuda')
                    dist.all_reduce(diff, op=dist.ReduceOp.MAX)
                    assert replayed.isfinite().all() and diff.item() < .003, (mode, diff.item())
                    diffs.append(diff.item())
                report['shared_replay_modes'] = ['changed_input','masked_routes','zero_weights','restored']
                report['shared_replay_diffs'] = diffs
            report['num_shared_experts'] = args.shared
            report['shared_precision'] = 'fp8_channelwise'
            if args.shared and len(x):
                first = run().clone()
                y.fill_(float('nan'))
                torch.testing.assert_close(compute(), first, rtol=0, atol=0)
                report['staged_reuse_checked'] = True
                expected, sf = quantize(x)
                actual_sf = b.shared_l1_acts_sf[:len(x)]
                torch.testing.assert_close(actual_sf, sf, rtol=1e-6, atol=0)
                # Reciprocal lowering can select either neighbor at FP8 ties.
                # Verify round-to-nearest error, not identical tie direction.
                z = x.float() / actual_sf
                half_ulp = torch.exp2(torch.floor(torch.log2(z.abs().clamp_min(2.**-6))) - 4)
                error = (b.shared_l1_acts[:len(x)].float() - z).abs()
                assert torch.all(error <= half_ulp + z.abs() * 1e-6 + 1e-7)
                report['fp8_input_rounding_checked'] = True
            if os.environ.get('RESULT_DIR'):
                p=Path(os.environ['RESULT_DIR']);p.mkdir(parents=True,exist_ok=True)
                (p/f'rank{rank}.json').write_text(json.dumps(report,indent=2))
            dist.barrier()
        finally:
            b.destroy()


if __name__ == '__main__':
    main()
