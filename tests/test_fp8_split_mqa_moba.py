"""Native FP8 Split and MXFP4 Verify4, with a score-independent tie oracle."""

from unittest import SkipTest

import torch

import deep_gemm
from utils import is_ppu1v5_device


if not is_ppu1v5_device():
    if __name__ == "__main__":
        raise SystemExit(0)
    raise SkipTest("Verify4 requires M890")


def _inputs(capacity):
    q = torch.ones((8, 32, 256), dtype=torch.bfloat16, device="cuda")
    n = (capacity + 3) // 4
    keys = torch.full((2 * n, 256), 0x38, device="cuda", dtype=torch.uint8)  # E4M3 one
    scales = torch.ones(2 * n, device="cuda")
    table = torch.empty((2, capacity + 17), device="cuda", dtype=torch.int32)[:, :capacity]
    ids = torch.arange(2 * n, dtype=torch.int32, device="cuda").view(2, n).flip(1)
    table[:, 3::4] = ids[:, :capacity // 4] * 4 + 3
    slots = torch.arange(2, device="cuda", dtype=torch.int64).repeat_interleave(4)
    lengths = torch.arange(capacity - 3, capacity + 1, device="cuda", dtype=torch.int32).repeat(2)
    return q, keys, scales, table, slots, lengths


def _expected(args, order):
    # Q is constant per row, K is all ones. Ranking is by signed scale.
    q, _, scales, table, slots, lengths = args
    ids = (order[:, None].long() * 512 + torch.arange(512, device="cuda")).flatten()
    ids = ids[ids < table.shape[1] // 4]
    physical = table[slots, 3::4][:, ids] // 4
    scores = scales[physical] * q[:, 0, :1].float()
    scores.masked_fill_(ids[None, :] >= ((lengths - 1) // 4)[:, None], -torch.inf)
    chosen = scores.argsort(dim=1, descending=True, stable=True)[:, :511]
    out = ids[chosen.sort(dim=1).values].int()
    out[(lengths <= 2048) | (slots < 0)] = 0
    return out


def test_split_verify4_replay():
    capacity = 192 * 1024
    args = _inputs(capacity)
    q, keys, scales, table, slots, lengths = args
    order = torch.arange(95, -1, -1, dtype=torch.int32, device="cuda")
    graphs = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for compact in (False, True):
            size = deep_gemm.get_moba_verify4_workspace_size(8, capacity, compact)
            assert size == 8 * (1028 + (capacity // 4) * (2 if compact else 4))
            work = torch.empty(size, dtype=torch.uint8, device="cuda")
            out = torch.empty((8, 511), dtype=torch.int32, device="cuda")
            kw = dict(scan_order=order, compressed=compact, workspace=work, out=out)
            fn = deep_gemm.fp8_split_paged_mqa_moba_topk_verify4
            assert fn(*args, **kw).data_ptr() == out.data_ptr()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                fn(*args, **kw)
            graphs.append((g, out, work))

        for case in range(5):
            if case == 1:
                # All entries have the same 16-bit prefix. Break ties in
                # the low bits, including a tie spanning rank 511.
                scales.copy_(1.0 + (torch.arange(scales.numel(), device="cuda") % 53).float() / 8192)
                q[1::2].neg_()
            elif case == 2:
                scales.uniform_(0.1, 2.0)
                slots.copy_(slots.flip(0))
                table[:, 3::4].copy_(table[:, 3::4].roll(77, 1))
                lengths[:4].sub_(capacity - 4096)
                lengths[4:].sub_(capacity - 65536)
            elif case == 3:
                slots[:4].fill_(-1)
                lengths[4:] = torch.arange(2047, 2051, device="cuda", dtype=torch.int32)
            elif case == 4:
                lengths[4:].fill_(capacity)
                scales.zero_()
            expected = _expected(args, order)
            for g, out, _ in graphs:
                g.replay()
                assert torch.equal(out, expected)
    torch.cuda.current_stream().wait_stream(stream)


def test_split_verify4_tail():
    for capacity in (4121, 32768, 65536, 131072):
        args = _inputs(capacity)
        args[2].uniform_(0.1, 2.0)
        order = torch.arange((capacity + 2047) // 2048, device="cuda", dtype=torch.int32)
        expected = _expected(args, order)
        q, keys, *rest = args
        actual = deep_gemm.fp8_split_paged_mqa_moba_topk_verify4(q, keys.view(torch.float8_e4m3fn), *rest,
                                                                scan_order=order)
        assert torch.equal(actual, expected)


def test_split_verify4_validation():
    q, keys, scales, table, slots, lengths = _inputs(4096)
    for args, kwargs in [
        ((q[:-1], keys, scales, table, slots, lengths), {}),
        ((q.new_empty(8, 32, 257)[:, :, :256], keys, scales, table, slots, lengths), {}),
        ((q.new_empty(8, 32, 512)[:, :, ::2], keys, scales, table, slots, lengths), {}),
        ((q, keys, scales.half(), table, slots, lengths), {}),
        ((q, keys, scales, table, slots.int(), lengths), {}),
        ((q, keys, scales, table, slots, lengths), {"topk": 512}),
        ((q, keys, scales, table, slots, lengths), {"workspace": keys[:1]}),
        ((q, keys, scales, table, slots, lengths), {"max_context_len": 4097}),
        ((q, keys, scales, table, slots, lengths), {"scan_order": lengths}),
        ((q, keys, scales, table, slots, lengths), {"out": table[0, :8 * 511].view(8, 511)}),
    ]:
        try:
            deep_gemm.fp8_split_paged_mqa_moba_topk_verify4(*args, **kwargs)
        except RuntimeError:
            continue
        raise AssertionError(f"invalid input accepted for {args[0].shape}, {list(kwargs)}")


def test_mxfp4_verify4_replay():
    # Compare against independently expanded E4M3 keys. Exercise padded
    # physical pages, contiguous storage and arbitrary row mappings.
    torch.manual_seed(211)
    cap = 192 * 1024
    q, _, scales, table, slots, lengths = _inputs(cap)
    n = len(scales)
    q.normal_()
    scales.fill_(1)
    table[:, 3::4] = torch.arange(n, device="cuda", dtype=torch.int32).view(2, -1) * 4 + 3
    order = torch.randperm(cap // 2048, device="cuda", dtype=torch.int32)
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.],
                       device="cuda")
    pages = torch.empty((n // 16, 16 * 136 + 32), device="cuda", dtype=torch.uint8)
    cache = pages[:, :16 * 136].view(-1, 16, 136)
    cache[..., :128].random_(0, 256)
    cache[..., 128:].random_(122, 134)
    fn = deep_gemm.fp8_fp4_paged_mqa_moba_topk_verify4
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn(q, cache, table, slots, lengths, scan_order=order)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = fn(q, cache, table, slots, lengths, scan_order=order)
        for case in range(4):
            if case == 1:
                table[:, 3::4].copy_(table[:, 3::4].roll(7, 1))
                lengths[:4].sub_(cap - 4096)
                slots.copy_(slots.flip(0))
            elif case == 2:
                cache[..., :128].fill_(0x22)
                cache[..., 128:].fill_(124)
                q[::2].fill_(-1)
            elif case == 3:
                cache[..., :128].zero_()
                slots[:4].fill_(-1)
            graph.replay()
            flat = cache.reshape(-1, 136)
            pairs = flat[:, :128]
            codes = torch.stack((pairs & 15, pairs >> 4), dim=-1).view(n, 8, 32)
            decoded = lut[codes.long()] * torch.exp2(flat[:, 128:].float() - 127)[:, :, None]
            keys = decoded.view(n, 256).to(torch.float8_e4m3fn)
            expected = deep_gemm.fp8_split_paged_mqa_moba_topk_verify4(
                q, keys, scales, table, slots, lengths, scan_order=order, compressed=False)
            assert torch.equal(result, expected)
            assert torch.equal(fn(q, flat, table, slots, lengths, scan_order=order), expected)
    torch.cuda.current_stream().wait_stream(stream)


def test_mxfp4_verify4_scale_fallback():
    # One dominant group and seven tiny ones. All scores share one
    # prefix and the FP32 values are exactly representable.
    cap = 8191
    q, _, scales, table, slots, lengths = _inputs(cap)
    keys = torch.empty((len(scales), 136), device="cuda", dtype=torch.uint8)
    keys[:, :128].fill_(0x22)
    keys[:, 128].fill_(132)
    keys[:, 129:].random_(116, 121)
    q[1::2].neg_()
    scales.copy_(torch.exp2(keys[:, 128:].float() - 127).sum(1))
    order = torch.arange(3, -1, -1, device="cuda", dtype=torch.int32)
    expected = _expected((q, keys, scales, table, slots, lengths), order)
    fn = deep_gemm.fp8_fp4_paged_mqa_moba_topk_verify4
    for compact in (True, False):
        assert torch.equal(fn(q, keys, table, slots, lengths, scan_order=order, compressed=compact), expected)
    for bad in (keys[:, :128], keys.float(), keys.view(-1, 8, 136)):
        try:
            fn(q, bad, table, slots, lengths)
        except RuntimeError:
            continue
        raise AssertionError("invalid MXFP4 layout was accepted")


def test_mxfp4_verify4_selector_tails():
    # Exercise both sides of each compressed selector size class. Scores
    # with different signs and exact ties exercise both radix digits.
    cap = 192 * 1024
    q, _, scales, table, slots, lengths = _inputs(cap)
    keys = torch.full((len(scales), 136), 0x22, device=q.device, dtype=torch.uint8)
    keys[:, 128:].random_(122, 134)
    scales.copy_(torch.exp2(keys[:, 128:].float() - 127).sum(1))
    q[1::2].neg_()
    order = torch.arange(cap // 2048 - 1, -1, -1, device=q.device, dtype=torch.int32)
    fn = deep_gemm.fp8_fp4_paged_mqa_moba_topk_verify4
    for groups in (2, 4, 8, 16, 24, 32, 40):
        boundary = groups * 4096
        lengths[:4] = torch.arange(boundary - 2, boundary + 2, device=q.device)
        lengths[4:] = torch.arange(boundary + 3, boundary + 7, device=q.device)
        expected = _expected((q, keys, scales, table, slots, lengths), order)
        assert torch.equal(fn(q, keys, table, slots, lengths, scan_order=order), expected)


def test_verify4_batched_boundary():
    # Exercise both bitmap words per thread, tails of 16-wide MMAs and
    # crossings of the shared ID buffer. Both signs and both cache formats
    # use the same independent, score-ordered reference.
    torch.manual_seed(315)
    cap = 192 * 1024
    q, fp8, scales, table, slots, lengths = _inputs(cap)
    q[4:].neg_()
    mx = torch.full((len(scales), 136), 0x22, dtype=torch.uint8, device=q.device)
    order = torch.randperm(cap // 2048, device=q.device, dtype=torch.int32)
    size = deep_gemm.get_moba_verify4_workspace_size(len(q), cap, True)
    work = torch.full((size + 32,), 0x5A, device=q.device, dtype=torch.uint8)
    options = dict(scan_order=order, workspace=work[16:-16])
    for context, count in ((4096, 257), (4096, 511), (4096, 513), (98308, 513),
                           (98309, 1025), (102400, 2049),
                           (cap, 511), (cap, 512), (cap, 513), (cap, 514), (cap, 1023),
                           (cap, 1024), (cap, 1025), (cap, 2047), (cap, 2048), (cap, 2049),
                           (102400, 4096), (131072, 4096), (cap, 4096), (cap, 4097),
                           (102400, 13824), (131072, 16384), (cap, 16383), (cap, 16384),
                           (cap, 16385), (cap, 24575), (cap, 24576), (cap, 24577),
                           (cap, 30719), (cap, 30720), (cap, 32769), (cap, 38399),
                           (cap, 38400)):
        n = (context - 1) // 4
        lengths.copy_(torch.arange(context - 3, context + 1, device=q.device).repeat(2))
        for slot in range(2):
            # Select 256 from the boundary. All values in it have the
            # same high bits, including ties at different logical IDs.
            physical = table[slot, 3:4 * n:4] // 4
            ids = physical[torch.randperm(n, device=q.device)]
            mx[ids, 128:] = 133 if slot else 125
            mx[ids[:255], 128:] = 125 if slot else 133
            edge = ids[255:255 + count]
            mx[edge, 128] = 132
            mx[edge, 129:] = torch.randint(116, 121, (count, 7), dtype=torch.uint8, device=q.device)
            if context == 4096 and count < 512:
                # Cached low half is zero, including in the partial final group.
                mx[edge, 128:] = 127
            elif count == 513:
                mx[edge, 129:] = 119
        scales.copy_(torch.exp2(mx[:, 128:].float() - 127).sum(1))
        ref = _expected((q, fp8, scales, table, slots, lengths), order)
        assert torch.equal(deep_gemm.fp8_split_paged_mqa_moba_topk_verify4(
            q, fp8, scales, table, slots, lengths, **options), ref)
        assert torch.equal(deep_gemm.fp8_fp4_paged_mqa_moba_topk_verify4(
            q, mx, table, slots, lengths, **options), ref)
        assert (work[:16] == 0x5A).all() and (work[-16:] == 0x5A).all()


def test_mxfp4_verify4_boundary_replay():
    # The half-width need not be a multiple of 16. Cross the last complete
    # tile in opposite directions in one replay, then exercise a wide tie.
    torch.manual_seed(657)
    capacity = 16 * 1024 + 64
    q, _, scales, table, slots, lengths = _inputs(capacity)
    q[1::2].neg_()
    keys = torch.full((len(scales), 136), 0x22, dtype=torch.uint8, device="cuda")
    keys[:, 128] = 132
    keys[:, 129:].random_(116, 121)
    order = torch.randperm((capacity + 2047) // 2048, device="cuda", dtype=torch.int32)
    nbytes = deep_gemm.get_moba_verify4_workspace_size(len(q), capacity, True)
    assert nbytes == len(q) * (1028 + 2 * (capacity // 4))
    work = torch.full((nbytes + 32,), 0x5A, dtype=torch.uint8, device="cuda")
    fn = deep_gemm.fp8_fp4_paged_mqa_moba_topk_verify4
    kwargs = dict(scan_order=order, max_context_len=capacity, workspace=work[16:-16])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn(q, keys, table, slots, lengths, **kwargs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = fn(q, keys, table, slots, lengths, **kwargs)
        for a, b in [(8196, 8197), (8197, 8196), (capacity, 4096), (4096, capacity)]:
            lengths.copy_(torch.tensor([a, b], device="cuda", dtype=torch.int32).repeat_interleave(4)
                          + torch.arange(-3, 1, device="cuda", dtype=torch.int32).repeat(2))
            if a == 4096:
                keys[:, 129:].fill_(119)
            scales.copy_(torch.exp2(keys[:, 128:].float() - 127).sum(1))
            expected = _expected((q, keys, scales, table, slots, lengths), order)
            graph.replay()
            assert torch.equal(result, expected)
            assert (work[:16] == 0x5A).all() and (work[-16:] == 0x5A).all()
    torch.cuda.current_stream().wait_stream(stream)


def test_verify4_strided_query():
    torch.manual_seed(303)
    q, k, scales, table, slots, lengths = _inputs(8192)
    k.random_(32, 96)
    mx = torch.randint(256, (len(k), 136), device=q.device, dtype=torch.uint8)
    mx[:, 128:].random_(122, 134)
    order = torch.arange(4, device=q.device, dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Q split from a fused QK projection and a view with head padding.
        fused = q.new_empty(len(q), 33, 256)
        for view in (fused[:, :32], q.new_empty(len(q), 32, 288)[:, :, :256]):
            view.normal_()
            for fn, args in ((deep_gemm.fp8_split_paged_mqa_moba_topk_verify4, (k, scales)),
                             (deep_gemm.fp8_fp4_paged_mqa_moba_topk_verify4, (mx,))):
                inputs = (*args, table, slots, lengths)
                fn(view, *inputs, scan_order=order)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = fn(view, *inputs, scan_order=order)
                for _ in range(2):
                    view.normal_()
                    graph.replay()
                    assert torch.equal(result, fn(view.contiguous(), *inputs, scan_order=order))
    stream.synchronize()


def test_verify4_default_order():
    try:
        import deep_select
    except ImportError:
        raise SkipTest("default Verify4 order requires DeepSelect")
    cap = 65536
    q, keys, scales, table, slots, lengths = _inputs(cap)
    mx = torch.full((len(keys), 136), 0x22, device=q.device, dtype=torch.uint8)
    mx[:, 128:].fill_(127)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for fn, args in ((deep_gemm.fp8_split_paged_mqa_moba_topk_verify4, (keys, scales)),
                         (deep_gemm.fp8_fp4_paged_mqa_moba_topk_verify4, (mx,))):
            fn(q, *args, table, slots, lengths)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = fn(q, *args, table, slots, lengths)
            for n in (cap, 4096):
                lengths.fill_(n)
                scores = torch.ones((len(q), cap // 4), device=q.device)
                scores[:, (n - 1) // 4:] = -torch.inf
                expected = deep_select.topk(scores, 511, sorted=False, return_value=False, indices_type=torch.int32)[1]
                graph.replay()
                assert torch.equal(result, expected)
    stream.synchronize()


def test_mxfp4_verify4_extreme_scales():
    q, _, scales, table, slots, lengths = _inputs(8192)
    keys = torch.full((len(scales), 136), 0x22, device=q.device, dtype=torch.uint8)
    order = torch.arange(4, device=q.device, dtype=torch.int32)
    fn = deep_gemm.fp8_fp4_paged_mqa_moba_topk_verify4
    for cancel in (False, True):
        # Even one unscaled K32 term overflows FP32. The final score
        # stays finite after query scaling or opposite-sign cancellation.
        q.fill_(1. if cancel else 2. ** -12)
        q[1::2].neg_()
        keys[:, 128:].fill_(250)
        keys[1::2, 128:].fill_(251)
        if cancel:
            keys[:, 16:32].fill_(0xaa)
            keys[:, 130:].fill_(127)
            keys[1::2, 130:].fill_(128)
        scales.copy_(torch.where(keys[:, 128] == 250, 1., 2.))
        expected = _expected((q, keys, scales, table, slots, lengths), order)
        for compact in (False, True):
            size = deep_gemm.get_moba_verify4_workspace_size(len(q), 8192, compact)
            work = torch.empty(size, device=q.device, dtype=torch.uint8)
            actual = fn(q, keys, table, slots, lengths, scan_order=order, compressed=compact, workspace=work)
            assert torch.equal(actual, expected)
            if not compact:
                scores = work[len(q) * 1028:].view(torch.float32).reshape(len(q), -1)
                factor = 192. if cancel else 2. ** 119
                target = scales[table[slots, 3::4] // 4] * factor * q[:, 0, 0].sign().float()[:, None]
                valid = torch.arange(2048, device=q.device) < ((lengths - 1) // 4)[:, None]
                assert torch.equal(scores[valid], target[valid])


if __name__ == "__main__":
    test_verify4_strided_query()
    test_mxfp4_verify4_extreme_scales()
    try:
        test_verify4_default_order()
    except SkipTest as exc:
        print(exc)
    test_mxfp4_verify4_selector_tails()
    test_verify4_batched_boundary()
    test_mxfp4_verify4_boundary_replay()
    test_mxfp4_verify4_replay()
    test_mxfp4_verify4_scale_fallback()
    test_split_verify4_replay()
    test_split_verify4_tail()
    test_split_verify4_validation()
