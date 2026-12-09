"""Validate every output of the frozen 3129-case manifest, outside timed runs.

The independent reference decodes on CPU and uses framework FP32 matmul,
with TF32 disabled, rather than DeepGEMM. Reference rows are computed once
at each manifest group's fixed capacity. Chunking bounds temporary memory.
"""
from pathlib import Path
import argparse, itertools, json, torch
import deep_gemm as dg
import bench_network_dense as bench
from network_dense_cases import cases, case_id
from segmented_accuracy import FP8_DIFF_LIMIT

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
data = [x for x in cases('all') if x[0] == 'segmented']
assert len(data) == 3129
assert not args.output.exists(), 'Use a new evidence file; never silently resume partial validation.'

with args.output.open('w', buffering=1) as log:
    for (_, n, k), entries in itertools.groupby(data, lambda x: (x[0], x[2], x[3])):
        ms = [x[1] for x in entries]
        cap = max(ms)
        g = bench.Group('segmented', n, k, cap)
        weights = bench.decode(g.w, g.sb, list(range(n)), 8).cuda()
        reference = torch.empty((cap, n), dtype=torch.bfloat16, device='cuda')
        for r0 in range(0, cap, 256):
            r1 = min(cap, r0 + 256)
            lhs = bench.decode(g.x, g.sa, list(range(r0, r1)), 8).cuda()
            reference[r0:r1].copy_(lhs @ weights.T)
        torch.cuda.synchronize()
        del weights, lhs

        # Cross-check the framework reference using independent CPU float64
        # dots spread across row/column boundaries, not just the first block.
        rr = sorted({0, 15, 31, 63, cap // 2, cap - 1})
        cc = sorted({0, 1, 15, 31, 63, n // 3, n // 2, n - 1})
        lhs64 = bench.decode(g.x, g.sa, rr, 8).double()
        rhs64 = bench.decode(g.w, g.sb, cc, 8).double()
        ref64 = (lhs64 @ rhs64.T).bfloat16()
        ref_check = reference[torch.tensor(rr, device='cuda')[:, None],
                              torch.tensor(cc, device='cuda')].cpu()
        check_error = bench.error(ref_check, ref64)
        assert check_error < 1e-5, (n, k, 'reference', check_error)
        print('REFERENCE', n, k, cap, check_error, flush=True)

        for m in ms:
            sf = torch.empty_strided((m, k // 128), (1, (m + 3) // 4 * 4),
                                     device='cuda', dtype=torch.int32)
            sf.copy_(g.da[:m])
            out = g.dest[:m]
            # NaN poisoning catches any unwritten tail or missing tile.
            out.fill_(float('nan'))
            dg.experimental.fp8_gemm_nt_segmented_k256_fused(
                (g.a[:m], sf), (g.b, g.db), out)
            numerator = torch.zeros((), device='cuda')
            denominator = torch.zeros((), device='cuda')
            max_abs = torch.zeros((), device='cuda')
            bad = torch.zeros((), dtype=torch.int64, device='cuda')
            for r0 in range(0, m, 256):
                r1 = min(m, r0 + 256)
                x, y = out[r0:r1].float(), reference[r0:r1].float()
                delta = x - y
                numerator += delta.square().sum()
                denominator += (x.square() + y.square()).sum()
                max_abs = torch.maximum(max_abs, delta.abs().max())
                bad += (~torch.isfinite(x)).sum()
            error = (numerator / denominator.clamp_min(1e-30)).item()
            nonfinite = bad.item()
            result = dict(id=case_id('segmented', m, n, k), elements=m*n,
                          error=error, max_abs=max_abs.item(), nonfinite=nonfinite,
                          reference_spot_fp64_error=check_error,
                          status='pass' if error < FP8_DIFF_LIMIT and nonfinite == 0 else 'failed',
                          error_limit=FP8_DIFF_LIMIT, reference_kind='decoded_fp8_diagnostic',
                          coverage='every output element; no timing samples')
            print(json.dumps(result), file=log)
            assert result['status'] == 'pass', result
        print('GROUP_PASS', n, k, len(ms), flush=True)
        del g, reference, out, sf, x, y, delta
        torch.cuda.empty_cache()
