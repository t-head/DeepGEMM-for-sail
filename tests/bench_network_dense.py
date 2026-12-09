"""Identical packed-weight, contiguous NT benchmark for Sail and upstream DeepGEMM."""
import argparse
import itertools
import json
import statistics
from pathlib import Path

import torch
import deep_gemm as dg

from network_dense_cases import FORMATS, VISION, case_id, cases
from segmented_accuracy import FP8_DIFF_LIMIT


def rand_bf16(shape, generator):
    return torch.randn(shape, dtype=torch.bfloat16, generator=generator)


def values(rows, k, bits, gen):
    if bits == 16:
        return rand_bf16((rows, k), gen)
    if bits == 4:
        return torch.randint(-128, 128, (rows, k//2), dtype=torch.int8, generator=gen)
    # Draw across exponent, sign and mantissa, excluding E4M3FN NaN.
    x = torch.randint(0, 80, (rows, k), dtype=torch.uint8, generator=gen)
    signs = torch.randint(0, 2, x.shape, dtype=torch.uint8, generator=gen)
    return (x | (signs << 7)).view(torch.float8_e4m3fn)


def scales(rows, k, gen):
    exp = torch.randint(125, 130, (rows, k//32), dtype=torch.uint8, generator=gen)
    words = exp.view(torch.int32)
    padded = torch.empty_strided(words.shape, (1, (rows+3)//4*4), dtype=torch.int32, device="cuda")
    return exp, padded.copy_(words)


def decode(x, exponents, indices, bits):
    if bits == 16:
        return x[indices].float()
    raw = x.view(torch.uint8)[indices]
    if bits == 8:
        v = raw.view(torch.float8_e4m3fn).float()
    else:
        lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        codes = torch.stack((raw & 15, raw >> 4), -1).flatten(1)
        v = lut[(codes & 7).long()] * torch.where(codes < 8, 1., -1.)
    return v * torch.exp2(exponents[indices].float()-127).repeat_interleave(32, 1)


class Group:
    def __init__(self, op, n, k, capacity):
        self.op, self.n, self.k = op, n, k
        self.cols = n//2 if op == "swiglu" else n
        self.norm = op in ("add_norm", "bias_add_norm")
        self.low = op == "segmented" or op in FORMATS[1:]
        self.abits = 4 if op == "fp4xfp4" else (8 if self.low else 16)
        self.bbits = 4 if op in ("fp4xfp4", "fp8xfp4") else self.abits
        # Keep identical generators and group capacity on each device.
        self.x = values(capacity, k, self.abits, torch.Generator().manual_seed(677))
        self.w = values(n, k, self.bbits, torch.Generator().manual_seed(173))
        self.a, self.b = self.x.cuda(), self.w.cuda()
        self.sa = self.sb = None
        if self.low:
            self.sa, self.da = scales(capacity, k, torch.Generator().manual_seed(451))
            self.sb, self.db = scales(n, k, torch.Generator().manual_seed(137))
        if op == "segmented":
            storage = torch.full((capacity, k//256, 384), float("nan"), device="cuda", dtype=self.a.dtype)
            self.a = storage[:, :, :256].copy_(self.a.view(capacity, k//256, 256))
        self.dest = torch.empty((capacity, self.cols), device="cuda", dtype=torch.bfloat16)
        self.bias = rand_bf16((1, n), torch.Generator().manual_seed(234))
        self.c = self.bias.cuda()
        self.check_cols = sorted({0, 1, 7, 15, 31, 63, self.cols//3, self.cols//2, self.cols-2, self.cols-1})
        weight_rows = list(range(n)) if self.norm else self.check_cols
        if op == "swiglu":
            weight_rows = weight_rows + [j+self.cols for j in weight_rows]
        self.ref_w = decode(self.w, self.sb, weight_rows, self.bbits)
        if self.norm:
            self.r0 = rand_bf16((capacity, n), torch.Generator().manual_seed(984))
            self.original = self.r0.cuda()
            self.r = torch.empty_like(self.original)
            self.gamma = rand_bf16((n,), torch.Generator().manual_seed(588))
            self.g = self.gamma.cuda()

    def run(self, m, warm, samples):
        op, n, k = self.op, self.n, self.k
        a, b, d = self.a[:m], self.b, self.dest[:m]
        read = (self.abits*m*k + self.bbits*n*k)//8
        logical = read + 2*m*self.cols
        if self.low:
            # Compact the activation's packed scale pitch exactly as in the upstream UT.
            da = torch.empty_strided((m, k//128), (1, (m+3)//4*4), device="cuda", dtype=torch.int32)
            ax, bx = (a, da.copy_(self.da[:m])), (b, self.db)
            logical += (m+n)*k//32
        reset = lambda: None
        if self.norm:
            r = self.r[:m]
            reset = lambda: r.copy_(self.original[:m])
            logical += 4*m*n + 2*n
        if op in FORMATS:
            logical += 2*n
        if op == "bf16_bias":
            call = lambda: dg.bf16_gemm_nt(a, b, d, c=self.c)
        elif op in FORMATS[1:]:
            call = lambda: dg.fp8_fp4_gemm_nt(ax, bx, d, c=self.c, recipe=(1, 1, 32))
        elif op == "segmented":
            call = lambda: dg.experimental.fp8_gemm_nt_segmented_k256(ax, bx, d)
        elif op == "swiglu":
            call = lambda: dg.experimental.bf16_gemm_nt_with_swiglu_n5632_k1024(a, b, d)
        elif op == "add_norm":
            call = lambda: dg.experimental.bf16_gemm_nt_with_add_norm_n1024_k2816(a, b, self.g, r, d)
        else:
            logical += 2*n
            call = lambda: dg.experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024(a, b, self.c[0], self.g, r, d)
        reset()
        call()
        rows = sorted({0, m//2, m-1})
        product = decode(self.x, self.sa, rows, self.abits) @ self.ref_w.T
        if self.norm:
            if op == "bias_add_norm":
                product += self.bias.float()
            expected_r = (product + self.r0[rows].float()).bfloat16()
            v = expected_r.float()
            expected = (v * torch.rsqrt(v.square().mean(1, keepdim=True)+1e-6) * self.gamma.float()).bfloat16()
            errors = [error(r[rows].cpu(), expected_r), error(d[rows].cpu(), expected)]
        else:
            if op == "swiglu":
                gate, up = product.chunk(2, dim=1)
                product = torch.nn.functional.silu(gate) * up
            elif op in FORMATS:
                product += self.bias[:, self.check_cols]
            rr = torch.tensor(rows, device="cuda")
            cc = torch.tensor(self.check_cols, device="cuda")
            errors = [error(d[rr[:, None], cc].cpu(), product.bfloat16())]
        limit = FP8_DIFF_LIMIT if op == "segmented" else 1e-5
        if not max(errors) < limit:
            raise ValueError(f"sampled numerical errors {errors}")
        times = device_times(call, reset, warm, samples)
        return dict(us=statistics.median(times), event_us=times, error=max(errors), logical_bytes=logical, error_limit=limit,
                    reference_kind="decoded_fp8_diagnostic" if op == "segmented" else "existing")


def device_times(call, reset, warm, samples):
    # Keep the stream busy until every event has been submitted. This prevents
    # CPU launch gaps from being charged to fast kernels on either backend.
    global backlog, blocker_a, blocker_b, blocker_d
    for _ in range(7):
        for _ in range(backlog):
            torch.mm(blocker_a, blocker_b, out=blocker_d)
        marker = torch.cuda.Event()
        marker.record()
        for _ in range(warm):
            reset()
            call()
        events = []
        for _ in range(samples):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            reset()
            start.record()
            call()
            end.record()
            events.append((start, end))
        queued = not marker.query()
        torch.cuda.synchronize()
        if queued:
            return [s.elapsed_time(e)*1000 for s, e in events]
        backlog = min(512, 2*backlog)
    raise RuntimeError("unable to establish a queued timing window")



def error(actual, expected):
    x, y = actual.double(), expected.double()
    return float((x-y).square().sum() / (x.square()+y.square()).sum().clamp_min(1e-30))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--op", choices=[*FORMATS, *VISION, "segmented"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--suite", choices=("base", "extra", "all"), default="base")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    global backlog, blocker_a, blocker_b, blocker_d
    backlog = 8
    blocker_a = torch.ones((4096, 4096), dtype=torch.bfloat16, device="cuda")
    blocker_b = torch.ones_like(blocker_a)
    blocker_d = torch.empty_like(blocker_a)
    torch.mm(blocker_a, blocker_b, out=blocker_d)
    torch.cuda.synchronize()
    old = {json.loads(s)["id"] for s in args.output.read_text().splitlines()} if args.output.exists() else set()
    data = [c for c in cases(args.suite) if not args.op or args.op == c[0]]
    if args.pilot:
        data = [c for c in data if c[1] in (1, 127, 512, 4096) and
                (c[0] in VISION or (c[2], c[3]) in ((3584, 3584), (25600, 6144), (5120, 3072)))]
    key = lambda c: (c[0], c[2], c[3])
    gpu = torch.cuda.get_device_name()
    with args.output.open("a", buffering=1) as f:
        for (op, n, k), group in itertools.groupby(data, key):
            pending = [m for _, m, _, _, _ in group if case_id(op, m, n, k) not in old]
            if not pending:
                continue
            print(op, n, k, len(pending), flush=True)
            g = Group(op, n, k, max(pending))
            for m in pending:
                row = dict(id=case_id(op, m, n, k), gpu=gpu, warmup=args.warmup, samples=args.samples)
                try:
                    row.update(g.run(m, args.warmup, args.samples), status="pass")
                except (ValueError, RuntimeError) as exc:
                    row.update(status="failed", message=str(exc)[:1800])
                print(json.dumps(row), file=f)
            del g


if __name__ == "__main__":
    main()
