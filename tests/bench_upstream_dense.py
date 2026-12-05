"""Replay the row-bias and fused SM100 test matrix against the installed sail API.

Pass the upstream deepseek-ai/DeepGEMM checkout at 09e7d8e with --upstream.
Its generators supply the shapes, layouts, quantizers, scales and references.
Only the case generator's architecture selector is overridden. The measured
operators and their launch checks run on the actual device.
"""

import argparse
import importlib.util
import json
import statistics
import sys
import types
from pathlib import Path
from unittest.mock import patch

import torch
import deep_gemm as dg
from deep_gemm import testing


def load_file(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(fn, warmup, samples, reset=lambda: None):
    for _ in range(warmup):
        reset()
        fn()
    events = []
    for _ in range(samples):
        reset()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        fn()
        end.record()
        events.append((start, end))
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) * 1000 for s, e in events)


def diff(a, b):
    # Algebraically the upstream calc_diff; chunk to bound scratch for 129280x4096.
    num = torch.zeros((), device=a.device, dtype=torch.float64)
    den = torch.zeros_like(num)
    for x, y in zip(a.reshape(-1).split(1 << 21), b.reshape(-1).split(1 << 21)):
        x, y = x.float(), y.float()
        num += (x - y).square().sum(dtype=torch.float64)
        den += (x.square() + y.square()).sum(dtype=torch.float64)
    return (num / den.clamp_min(1e-30)).item()


failures = []


def report(**fields):
    if fields["status"] == "failed" or fields.get("failures"):
        failures.append(fields["op"])
    print("UTJSON " + json.dumps(fields), flush=True)


def dense(args, g):
    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        for kernel, q, m, n, k, ma, mb, acc, out_dtype in g.enumerate_normal(dtype):
            if acc:
                continue  # Upstream skips bias=True + accumulate=True.
            op = (
                "bf16_bias"
                if q is None
                else ("fp4" if q.is_fp4_a else "fp8") + "x" + ("fp4" if q.is_fp4_b else "fp8")
            )
            layout = ("N" if ma.is_k_major() else "T") + ("T" if mb.is_k_major() else "N")
            case = dict(op=op, m=m, n=n, k=k, layout=layout, out=str(out_dtype).split(".")[-1])
            try:
                dense_case(args, g, kernel, q, m, n, k, ma, mb, out_dtype, case)
            except (RuntimeError, AssertionError, TypeError) as e:
                report(**case, status="failed", error=(str(e).splitlines() or [type(e).__name__])[0][:400])


def dense_case(args, g, kernel, q, m, n, k, ma, mb, out_dtype, case):
    torch.manual_seed(173)
    a, b, c, d, ref = g.generate_normal(
        m,
        n,
        k,
        ma,
        mb,
        False,
        out_dtype,
        kernel,
        use_bf16=q is None,
        use_ue8m0=q is not None,
        quant_config=q,
        with_bias=True,
    )
    opts = {}
    if q is not None:
        recipe, ra, rb = q.get_recipes()
        opts = dict(recipe=recipe, recipe_a=ra, recipe_b=rb)
    api = dg.bf16_gemm_nt if q is None else dg.fp8_fp4_gemm_nt
    run = lambda: api(a, b, d, c=c, **opts)
    saved = c.clone()
    run()
    err = diff(d, ref)
    assert err < (1e-5 if q is None else q.max_diff()), f"error={err}"
    assert torch.equal(c, saved), "bias changed"
    if args.contracts:
        keyword_opts = dict(opts, alpha=None)
        if q is not None:
            keyword_opts["disable_ue8m0_cast"] = False
        api(a, b, d, c=c, **keyword_opts)
        fp32 = torch.empty_like(d, dtype=torch.float32)
        api(a, b, fp32, **keyword_opts)
        assert diff(d, (fp32 + c.float()).to(out_dtype)) < 1e-5, "FP32 output + bias"
        del fp32
        for exclusions in ({"alpha": 1.0}, {"alpha": 0.75}, {"epilogue": object()}):
            try:
                api(a, b, d, c=c, **opts, **exclusions)
            except RuntimeError as error:
                assert "exclusive" in str(error)
            else:
                raise AssertionError("accepted an incompatible bias epilogue")
        cols = torch.tensor(sorted({0, 1, n // 2, n - 1}), device=d.device)
        rows = torch.tensor(sorted({0, m // 2, m - 1}), device=d.device)

        def decoded(pair, indices, fp4, major, gran_mn, gran_k):
            values, scales = pair
            if fp4:
                if major.is_mn_major():
                    codes = (values[indices // 2].int() >> ((indices % 2) * 4)[:, None]) & 15
                else:
                    packed = values[indices].int()
                    codes = torch.stack((packed & 15, (packed >> 4) & 15), dim=-1).flatten(1)
                lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=d.device)
                val = lut[codes & 7] * torch.where(codes < 8, 1.0, -1.0)
            else:
                val = values.view(torch.uint8)[indices].contiguous().view(torch.float8_e4m3fn).float()
            return val * scales[indices // gran_mn].repeat_interleave(gran_k, 1)[:, :k]

        if q is not None:
            lhs = decoded(a, rows, q.is_fp4_a, ma, 1, q.gran_k_a)
            rhs = decoded(b, cols, q.is_fp4_b, mb, 1 if q.is_fp4_b else q.gran_k_b, q.gran_k_b)
        else:
            lhs, rhs = a[rows].float(), b[cols].float()
        exact = (lhs.cpu().double() @ rhs.cpu().double().T + c[:, cols].cpu().double()).to(out_dtype)
        assert diff(d[rows][:, cols].cpu(), exact) < 1e-5, "sampled dequantized reference"
        alias_name = ("bf16_gemm_" if q is None else "fp8_fp4_gemm_") + case["layout"].lower()

        def alias_arg(v, major):
            if major.is_k_major():
                return v
            return v.T if q is None else (v[0].T, v[1].T)

        aliased = torch.empty_like(d)
        getattr(dg, alias_name)(alias_arg(a, ma), alias_arg(b, mb), aliased, c=c, **keyword_opts)
        assert torch.equal(d, aliased), "layout alias differs"
        fp32_alias = torch.empty_like(d, dtype=torch.float32)
        getattr(dg, alias_name)(alias_arg(a, ma), alias_arg(b, mb), fp32_alias, **keyword_opts)
        assert diff(d, (fp32_alias + c.float()).to(out_dtype)) < 1e-5, "alias FP32 output + bias"
        del fp32_alias
        assert torch.equal(c, saved), "alias changed bias"
        for _ in range(20 if q is not None else 1):
            run()
            assert torch.equal(d, aliased), "non-repeatable result"
        if q is not None:

            def to_fp8(pair):
                val, sf = pair
                if val.dtype == torch.float8_e4m3fn:
                    return pair
                if val.stride(-1) != 1:
                    return to_fp8((val.T, sf))[0].T, sf
                raw = val.view(torch.uint8)
                codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2)
                lut = torch.tensor(
                    [0, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C], dtype=torch.uint8, device=d.device
                )
                return (lut[(codes & 7).long()] | ((codes & 8) << 4)).view(torch.float8_e4m3fn), sf

            if q.is_fp4_a or q.is_fp4_b:
                api(to_fp8(a), to_fp8(b), aliased, c=c, **opts)
                assert diff(d, aliased) < 1e-14, "E2M1 recoding to E4M3"
            if case["layout"] == "NT" and m == 1 and n == 2112:

                def padded(sf, rows, recipe):
                    packed = packed_scale(sf, rows, k, recipe)
                    buf = torch.empty_strided(
                        packed.shape, (1, packed.stride(1) + 4), dtype=packed.dtype, device=d.device
                    )
                    return buf.copy_(packed)

                ap = padded(a[1], m, (1, q.gran_k_a))
                bp = padded(b[1], n, (1 if q.is_fp4_b else q.gran_k_b, q.gran_k_b))
                api(
                    (a[0], ap), (b[0], bp), aliased, c=c, recipe_a=(1, q.gran_k_a), recipe_b=(1, q.gran_k_b)
                )
                assert torch.equal(d, aliased), "padded packed scale K-stride"
    tensors = [a, b, c, d] if q is None else [*a, *b, c, d]
    logical = sum(t.numel() * t.element_size() for t in tensors)
    us = measure(run, args.warmup, args.samples)
    report(**case, status="pass", us=us, error=err, bytes=logical)


def packed_scale(sf, mn, k, recipe):
    gr, gk = recipe
    expanded = sf.repeat_interleave(gr, 0)[:mn]
    codes = (expanded.contiguous().view(torch.int32) >> 23).to(torch.uint8)
    codes = torch.nn.functional.pad(codes, (0, (-codes.shape[1]) % 4), value=127)
    words = codes.contiguous().view(torch.int32)
    dst = torch.empty_strided(words.shape, (1, (mn + 3) // 4 * 4), device=sf.device, dtype=torch.int32)
    return dst.copy_(words)


def experimental(args, root, math, helpers):
    # Execute the upstream test bodies including prefix and shifted-storage checks.
    suites = [
        "bf16_gemm_nt_with_add_norm_n1024_k2816",
        "bf16_gemm_nt_with_bias_add_norm_n1024_k1024",
        "bf16_gemm_nt_with_swiglu_n5632_k1024",
        "fp8_gemm_nt_segmented_k256",
    ]
    for name in suites:
        errors = []
        last = {}
        deterministic = False

        def set_deterministic(on):
            nonlocal deterministic
            deterministic = on
            dg.use_deterministic_algorithms(on)

        def checked(ok, message=""):
            if not ok:
                errors.append(message)

        def watch(api, op):
            def wrapped(*inputs, **kw):
                timed_prefix = deterministic and args.time_prefixes
                before = inputs[-2].clone() if timed_prefix and "norm" in op else None
                result = api(*inputs, **kw)
                a, b = inputs[:2]
                arrays = list(inputs)
                if isinstance(a, tuple):
                    arrays = [*a, *b, inputs[2]]
                    data_a, data_b = a[0], b[0]
                else:
                    data_a, data_b = a, b
                is_norm = "norm" in op
                last.update(
                    call=lambda: api(*inputs, **kw),
                    op=op,
                    m=data_a.size(0),
                    n=data_b.size(0),
                    k=data_b.size(1),
                    residual=inputs[-2] if is_norm else None,
                    nbytes=sum(x.numel() * x.element_size() for x in arrays)
                    + (inputs[-2].numel() * 2 if is_norm else 0),
                )
                if timed_prefix:
                    reset = lambda: inputs[-2].copy_(before) if before is not None else None
                    us = measure(lambda: api(*inputs, **kw), args.warmup, args.samples, reset)
                    report(
                        op=op,
                        m=last["m"],
                        n=last["n"],
                        k=last["k"],
                        layout="NT",
                        out="bfloat16",
                        bytes=last["nbytes"],
                        status="prefix",
                        us=us,
                    )
                return result

            return wrapped

        def bench(fn, *unused, **kw):
            fn()
            residual = last["residual"]
            saved = residual.clone() if residual is not None else None
            us = measure(
                last["call"],
                args.warmup,
                args.samples,
                lambda: residual.copy_(saved) if saved is not None else None,
            )
            report(
                op=last["op"],
                m=last["m"],
                n=last["n"],
                k=last["k"],
                layout="NT",
                out="bfloat16",
                status="pass" if not errors else "failed",
                us=us,
                bytes=last["nbytes"],
            )
            return us * 1e-6

        exp = types.SimpleNamespace(**{name: watch(getattr(dg.experimental, name), name)})
        api = types.SimpleNamespace(
            experimental=exp,
            fp8_fp4_gemm_nt=watch(dg.fp8_fp4_gemm_nt, "segmented_contiguous"),
            transform_sf_into_required_layout=packed_scale,
            use_deterministic_algorithms=set_deterministic,
        )
        helpers.assert_check = checked
        helpers.assert_bitwise_equal = lambda x, y, msg: checked(torch.equal(x, y), msg)
        helpers.bench_kineto = bench
        with patch.dict(
            sys.modules, {"deep_gemm": api, "deep_gemm.utils": math, "deep_gemm.testing": helpers}
        ):
            test = load_file(root / "tests" / "experimental" / ("test_sm100_" + name + ".py"))
        try:
            torch.manual_seed(173)
            test.test()
        except (RuntimeError, AssertionError, TypeError) as e:
            errors.append((str(e).splitlines() or [type(e).__name__])[0])
        report(op=name, status="contract", failures=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--suite", choices=("all", "dense", "experimental"), default="all")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument(
        "--contracts",
        action="store_true",
        help="also verify layout aliases, repeatability and sampled decoded values",
    )
    parser.add_argument(
        "--time-prefixes",
        action="store_true",
        help="time the upstream deterministic prefix and shifted-row calls as well",
    )
    parser.add_argument(
        "--strict", action="store_true", help="exit with an error after reporting every unsuccessful case"
    )
    args = parser.parse_args()
    math = load_file(args.upstream / "deep_gemm" / "utils" / "math.py")
    # Only imported by grouped-case generators, which this runner does not call.
    for name in ("get_mk_alignment_for_contiguous_layout", "set_mk_alignment_for_contiguous_layout"):
        setattr(math, name, getattr(dg, name, None))
    helpers = types.SimpleNamespace(
        get_arch_major=lambda: 10, calc_diff=diff, count_bytes=testing.count_bytes
    )
    with patch.dict(sys.modules, {"deep_gemm.testing": helpers, "deep_gemm.utils": math}):
        gen = load_file(args.upstream / "tests" / "generators.py")
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.suite in ("all", "experimental"):
        experimental(args, args.upstream, math, helpers)
    if args.suite in ("all", "dense"):
        dg.use_deterministic_algorithms(True)
        try:
            dense(args, gen)
        finally:
            dg.use_deterministic_algorithms(False)
    if args.strict and failures:
        raise SystemExit(f"{len(failures)} unsuccessful cases or contract groups")


if __name__ == "__main__":
    main()
