"""Run on an M890P with the SAIL build of PyTorch and HGGC."""

import torch

import deep_gemm
from deep_gemm.moba_native import DynamicMobaRouter, MobaRouter, RaggedMobaRouter
from utils import is_ppu1v5_device


if not is_ppu1v5_device():
    if __name__ == "__main__":
        print("Paged MoBA logits require M890")
        raise SystemExit(0)
    from unittest import SkipTest
    raise SkipTest("Paged MoBA logits require M890")


def test_q8k4(indexer="bf16"):
    torch.manual_seed(708)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    for start, rows in [
        (0, 1),
        (0, 19),
        (2040, 17),
        (4102, 65),
        (32704, 4),
        (33007, 3),
        (131073, 5),
        (64000, 67),
        (65533, 67),
        (262143, 1),
        (65532, 63),
        (131055, 64),
        (132097, 129),
        (50007, 133),
        (119811, 137),
        (151291, 130),
        (1048572, 4),
    ]:
        pages = (start + rows + 63) // 64
        table = torch.randperm(pages, dtype=torch.int32)
        raw = torch.zeros((pages, 11776), dtype=torch.uint8)
        k = raw[:, 9216:11392].view(pages, 16, 136)
        k[:, :, :128].random_(0, 256)
        k[:, :, 128:].random_(125, 129)
        q = torch.randint(-3, 4, (rows, 1, 256)).to(torch.bfloat16)
        q[0].zero_()  # All visible scores tie.
        router = MobaRouter(rows, start, "cuda", tile=128 if rows >= 128 else 64, retain=True, indexer=indexer)
        ids, pos = router(q.repeat(1, 32, 1).cuda(), raw.cuda()[:, 9216:11392].view_as(k), table.cuda())
        assert torch.equal(pos.cpu(), torch.arange(start, start + rows))
        packed = k[table.long()].reshape(-1, 136)
        bits = torch.stack((packed[:, :128] & 15, packed[:, :128] >> 4), -1).flatten(1)
        values = lut[(bits & 7).long()] * (1 - 2 * (bits >> 3).float())
        scale = torch.exp2(packed[:, 128:].float() - 127).repeat_interleave(32, 1)
        # Integer q is represented exactly by the MXFP8 path.
        scores = q[:, 0].float() @ (values * scale).T
        for i, result in enumerate(ids.cpu().long()):
            stop = (start + i) // 4
            count = min(stop, 511)
            # Full rows with equal scores overflow the compact list.
            torch.testing.assert_close(router.scores[i, :stop].cpu(), scores[i, :stop], rtol=0, atol=0)
            assert router.scores[i, stop:].isneginf().all()
            selected = result[:count]
            assert (result[count:] == -1).all()
            assert ((selected >= 0) & (selected < stop)).all()
            assert len(selected.unique()) == count
            expected = scores[i, :stop].topk(count).values
            got = scores[i, selected].sort(descending=True).values
            torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_group_boundary_ties(indexer="bf16"):
    # Exactly 600 high blocks, one per group. No compact list overflow,
    # but more ties than fit in the boundary buffer. Vary both launch paths.
    for start, rows in [(98304, 128), (262144, 128), (1048572, 4)]:
        cache = torch.zeros(((start + rows + 63) // 64, 16, 136), dtype=torch.uint8, device="cuda")
        cache[:, :, 128:] = 127
        cache[:600, 0, 0] = 2
        pages = torch.arange(len(cache), dtype=torch.int32, device="cuda")
        q = torch.ones((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        route = MobaRouter(rows, start, "cuda", tile=128, indexer=indexer)
        ids, _ = route(q, cache, pages)
        chosen = ids.cpu().long().sort(dim=1).values
        assert ((chosen >= 0) & (chosen < 600 * 16) & (chosen % 16 == 0)).all()
        assert (chosen[:, 1:] > chosen[:, :-1]).all()


def test_small_query_scales():
    # The pooled query times a unit E2M1 key at scale 2**32 is exactly
    # 0.5 per channel. An absolute floor on the Q maximum loses all 511 winners.
    start = 4096
    for rows in (1, 4, 64, 4096):
        pages = (start + rows + 63) // 64
        q = torch.full((rows, 32, 256), 2. ** -33, dtype=torch.bfloat16, device="cuda")
        table = torch.arange(pages, dtype=torch.int32, device="cuda")
        cache = torch.full((pages, 16, 136), 159, dtype=torch.uint8, device="cuda")
        cache[..., :128] = 0xaa
        cache.view(-1, 136)[1:1023:2, :128] = 0x22
        winners = torch.arange(1, 1023, 2, device="cuda", dtype=torch.int32)
        for mode in ("bf16", "fp8", "fp8_pipeline", "fp8_vector_pipe_row"):
            route = MobaRouter(rows, start, "cuda", indexer=mode, retain=True)
            ids, _ = route(q, cache, table)
            assert torch.equal(ids.sort(1).values, winners.expand(rows, -1))
            if route.scores is not None:
                assert (route.scores[:, 1:1023:2] == 128).all()
                assert (route.scores[:, :1024:2] == -128).all()


def test_decode_cutoff():
    """Check direct and paged selection with a partial final page and stale scratch."""
    torch.manual_seed(615)
    for rows, start in [(1, 4079), (2, 8189), (3, 36841), (4, 98300),
                        (1, 98308), (1, 262151), (1, 1048521)]:
        pages = (start + rows + 63) // 64
        q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        cache = torch.randint(0, 256, (pages, 16, 136), device="cuda", dtype=torch.uint8)
        cache[..., 128:].random_(122, 134)
        table = torch.randperm(pages, device="cuda", dtype=torch.int32)
        route = MobaRouter(rows, start, "cuda", retain=True, indexer="fp8_vector_pipe_row")
        route(q, cache, table, stage=1)
        scores = route.scores
        col = torch.arange(route.width, device="cuda")
        end = (start + torch.arange(rows, device="cuda")) // 4
        for ties in (None, 0, 32, 64, 65, 1024):
            if ties is not None:
                # Put the exact cutoff inside a single coarse bin, and
                # the unique maximum in the very last valid position.
                scores.fill_(-1.0 if ties else -0.0)
                if ties:
                    scores[:, :499] = 8.0
                    scores[:, 499:499 + ties] = 4.0 + col[499:499 + ties] * 2.0 ** -20
                    scores.scatter_(1, (end - 1)[:, None], 16.0)
                scores.masked_fill_(col >= end[:, None], -torch.inf)
                route.work[5].copy_(scores.view(rows, -1, 16).amax(2))
            route.work[6].fill_(-1)
            route.blocks.fill_(-2)
            ids, _ = route(q, cache, table, stage=2)
            assert ((ids >= 0) & (ids < end[:, None])).all()
            assert (ids.sort(1).values.diff(dim=1) > 0).all()
            assert torch.equal(scores.gather(1, ids.long()).sort(1, descending=True).values, scores.topk(511).values)


def test_decode_high_bucket():
    # Cross the 511-peak threshold on consecutive uses of the same scratch.
    # Above the threshold, both 512 and 1024 would share the last coarse bin.
    start = 262144 + 64
    pages = torch.arange(start // 64 + 1, dtype=torch.int32, device="cuda")
    cache = torch.full((len(pages), 16, 136), 0x22, dtype=torch.uint8, device="cuda")
    q = torch.ones((4, 32, 256), dtype=torch.bfloat16, device="cuda")
    router = MobaRouter(4, start, "cuda", indexer="fp8_vector_pipe_row")
    for high in (511, 510, 512, 0):
        cache[..., 128:] = 127
        if high >= 511:
            cache[..., 128:] = 128
        cache[:high, 0, 128:] = 129
        args = q, cache, pages
        ids, _ = router(*args)
        scores = deep_gemm.fp8_fp4_paged_mqa_moba_logits(*args, start)
        assert torch.equal(scores.gather(1, ids.long()).sort(1).values, scores.topk(511).values.flip(1))
        assert (ids.sort(1).values.diff(dim=1) > 0).all()
        if high >= 511:
            # Buffer::count follows 256 histogram words and the winning bin.
            assert router.work[6][0, 257].item() == high


def test_fp8_indexers():
    for mode in ("fp8_k32", "fp8", "fp8_single", "fp8_single_fp32", "fp8_fused", "fp8_pipeline"):
        test_q8k4(mode)
        test_group_boundary_ties(mode)


def test_fp8_group_scales_and_replay():
    for mode in ("fp8", "fp8_single", "fp8_single_fp32", "fp8_fused", "fp8_pipeline"):
        _test_fp8_group_scales_and_replay(mode)


def _test_fp8_group_scales_and_replay(mode):
    # Exercise all signed E2M1 codes on one active channel, at every normal
    # LUT exponent and beyond both limits. Change paths inside a captured graph.
    rows, start = 65, 16384
    table = torch.randperm((rows + start + 63) // 64, dtype=torch.int32, device="cuda")
    cache = torch.zeros((len(table), 16, 136), dtype=torch.uint8, device="cuda")
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    codes = torch.arange(16, device="cuda", dtype=torch.uint8)
    cache[:, :, 0] = codes
    cache[:, :, 128:] = 127
    q = torch.ones((rows, 32, 256), dtype=torch.bfloat16, device="cuda")
    r = MobaRouter(rows, start, "cuda", tile=64, retain=True, indexer=mode)
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        r(q, cache, table)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            r(q, cache, table)
        for e in [121, *range(122, 134), 134, 119, 127]:
            cache[:, :, 128] = e
            graph.replay()
            values = torch.cat([lut, -lut]) * (2.0 ** (e - 127))
            torch.testing.assert_close(r.scores[:, :16], values.expand(rows, -1), rtol=0, atol=0)
            assert bool(r.work[3].view(torch.uint8)[-4:].any()) == (e < 122 or e > 133)
        q[:, :, :32] = 1.0 / 256
        graph.replay()
        assert r.work[3].view(torch.uint8)[-4:].any()
        torch.testing.assert_close(r.scores[:, :16], values.expand(rows, -1) / 256, rtol=0, atol=0)
        q.fill_(1)
        graph.replay()
        assert not r.work[3].view(torch.uint8)[-4:].any()
        torch.cuda.synchronize()


def test_fused_shortlist_replay():
    # One E2M1 channel gives known scores. Change the distribution inside
    # the same graph, covering both shortlist limits and the tie fallback.
    with torch.cuda.stream(torch.cuda.Stream()):
        for start in (29001, 58007, 300003):
            rows = 128
            table = torch.arange((start + rows + 63) // 64, dtype=torch.int32, device="cuda")
            cache = torch.zeros((len(table), 16, 136), dtype=torch.uint8, device="cuda")
            cache[:, :, 128:] = 127
            q = torch.ones((rows, 32, 256), dtype=torch.bfloat16, device="cuda")
            r = MobaRouter(rows, start, "cuda", retain=True, indexer="fp8_fused")
            r(q, cache, table)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                r(q, cache, table)
            for size in (450, 511, 700, 2048, 2049, 3000, 0, -1, 450):
                cache[:, :, 0] = 10 if size < 0 else 0
                if size > 0:
                    cache[:size, 0, 0] = 2
                graph.replay()
                ids = r.blocks.long().sort(dim=1).values
                assert (ids[:, 1:] > ids[:, :-1]).all()
                assert ((ids >= 0) & (ids < r.positions[:, None] // 4)).all()
                actual = r.scores.gather(1, ids).sort(dim=1).values
                expected = torch.topk(r.scores, 511).values.flip(1)
                assert torch.equal(actual, expected)
                if start == 300003 and size > 0:
                    # Buffer layout is 256 histogram slots, bin, count,
                    # followed by two 2048-entry arrays.
                    counts = r.work[6].flatten()[: rows * 4354].view(rows, 4354)[:, 257]
                    if size < 511:
                        assert (counts == r.positions // 4).all()
                    else:
                        assert (counts == size).all()
            # A biased prefix raises the medium pilot cutoff above the
            # 511th score. Long rows must cope with a zero first group.
            cache[:, :, 0] = 0
            cache[4:24, :, 0] = 2
            graph.replay()
            got = r.scores.gather(1, r.blocks.long()).sort(dim=1).values
            assert torch.equal(got, torch.topk(r.scores, 511).values.flip(1))
            torch.cuda.synchronize()


def test_pipeline_replay():
    # Exercise both guarded kernels inside one graph. Cover a partial Q panel,
    # misaligned but contiguous queries and a final tile of fewer than 128 rows.
    torch.manual_seed(1381)
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows, start, tile, offset in [
            (259, 82001, 192, 0),
            (159, 13057, 256, 1),
            (257, 0, 256, 0),
            (129, 230113, 192, 0),
        ]:
            pages = (start + rows + 63) // 64
            table = torch.randperm(pages, dtype=torch.int32, device="cuda")
            cache = torch.empty((pages, 16, 136), dtype=torch.uint8, device="cuda")
            cache[:, :, :128].random_(0, 256)
            cache[:, :, 128:].random_(122, 134)
            raw = torch.randn(rows * 8192 + offset, dtype=torch.bfloat16, device="cuda")
            q = raw[offset:].view(rows, 32, 256)
            q[0].zero_()
            ref = MobaRouter(rows, start, "cuda", tile=tile, retain=True, indexer="fp8_fused")
            r = MobaRouter(rows, start, "cuda", tile=tile, retain=True, indexer="fp8_pipeline")
            r(q, cache, table)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                r(q, cache, table)
            for e in (127, 121, 133, 134, 122, 127):
                cache[:, 0, 128] = e
                q[1, :, :32] = 1.0 / 2048 if e == 122 else 1.0
                ref(q, cache, table)
                graph.replay()
                assert torch.equal(r.positions, ref.positions)
                assert torch.equal(r.scores, ref.scores)
                assert torch.equal(r.work[3].view(torch.uint8)[-4:], ref.work[3].view(torch.uint8)[-4:])

                def selected(router):
                    ids = router.blocks
                    values = router.scores.gather(1, ids.long().clamp_min(0))
                    return values.masked_fill(ids < 0, -torch.inf).sort().values

                assert torch.equal(selected(r), selected(ref))
            torch.cuda.synchronize()


def test_compact_replay(indexer="fp8_vector_pipe_row"):
    """Check matrix-free selection against every visible single-MMA score."""
    torch.manual_seed(981)
    with torch.cuda.stream(torch.cuda.Stream()):
        cases = [
            (67, 0, 64, 0),
            (11, 4051, 64, 0),
            (5, 6200, 64, 0),
            (159, 13057, 256, 1),
            (49, 57219, 64, 0),
            (259, 82001, 192, 0),
            (129, 230113, 192, 0),
        ]
        cases += [(4096, 61439, 4096, 0), (4096, 61440, 4096, 1), (528, 65021, 512, 0)]
        # More than 8192 groups per row. Exercise both mask words,
        # incomplete final vectors and a second pass on stale scratch.
        cases += [(512, 525013, 512, 0)]
        # Keep the group layout for the last 16 rows. Include signed,
        # tied, and out-of-window scores in the tests below.
        cases += [(528, 65797, 512, 1), (1056, 130821, 1024, 0)]
        # Cover 2/4 warps, a partial cache panel and a final short tile.
        cases += [(527, 65797, 512, 1), (784, 99123, 832, 0), (1024, 131071, 1024, 0)]
        # 36, 48 and 60 items per thread have partial second mask words.
        cases += [(512, 556544, 512, 0), (512, 761344, 512, 1), (512, 949759, 512, 0)]
        # Padded widths 128 mod 256, a short fifth range and a
        # nonuniform last query tile. Include long single-scale rows.
        cases += [(512, 262145, 512, 0), (560, 589819, 512, 0), (65, 2048, 64, 1), (512, 65311, 512, 1)]
        for rows, start, tile, offset in cases:
            pages = (start + rows + 63) // 64
            table = torch.randperm(pages, dtype=torch.int32, device="cuda")
            cache = torch.empty((pages, 16, 136), dtype=torch.uint8, device="cuda")
            cache[:, :, :128].random_(0, 256)
            cache[:, :, 128:].random_(122, 134)
            raw = torch.randn(rows * 8192 + offset, dtype=torch.bfloat16, device="cuda")
            q = raw[offset:].view(rows, 32, 256)
            q[0].zero_()
            ref = MobaRouter(rows, start, "cuda", tile=tile, retain=True, indexer="fp8_pipeline")
            r = MobaRouter(rows, start, "cuda", tile=tile, indexer=indexer)
            assert r.scores is None and r.sort_keys.dtype == torch.int16
            assert r.sort_keys.numel() == min(rows, tile) * r.width // (2 if r.windowed else 1)
            r(q, cache, table)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                r(q, cache, table)

            def compare():
                ref(q, cache, table)
                r.sort_keys.fill_(32767)
                graph.replay()
                if start == 525013:
                    r(q, cache, table, stage=2)
                assert torch.equal(r.positions, ref.positions)
                ids = r.blocks.long()
                end = r.positions[:, None] // 4
                used = torch.arange(511, device="cuda")[None, :] < end
                assert torch.where(used, (ids >= 0) & (ids < end), ids == -1).all()
                v = ids.sort(1).values
                assert not ((v[:, 1:] == v[:, :-1]) & (v[:, 1:] >= 0)).any()
                actual = ref.scores.gather(1, ids.clamp_min(0)).masked_fill(~used, -torch.inf)
                expect = torch.topk(ref.scores, min(511, ref.width)).values
                assert torch.equal(actual.sort(descending=True).values[:, : expect.shape[1]], expect)

            for e in (127, 121, 133, 134, 122, 127):
                cache[:, 0, 128] = e
                q[1, :, :32] = 1.0 / 2048 if e == 122 else 1.0
                compare()
            if start in (13057, 82001, 65797):
                # Force thousands of equal prefixes, including unequal FP32
                # suffixes, and an adversarial prefix of excessive scores.
                q.fill_(1)
                cache[:, :, 128:] = 127
                cache[:, :, :128] = 0
                for code in (0, 10, 2):
                    cache[:, :, 0] = code
                    compare()
                cache[:, :, :128] = 0x66
                cache[:, :, 0].random_(0x60, 0x67)
                compare()
                cache[:, :, :128] = 0
                cache[table[:24].long(), :, 0] = 3
                compare()
            torch.cuda.synchronize()


def test_gather_padding_and_scales():
    # Padded pages, partial rows, nonstandard pitch and an 8-byte alignment
    # fallback must all preserve the MX operands and explicit-scale flag.
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(702)
        rows, start = 528, 66027
        pages = (start + rows + 63) // 64
        table = torch.randperm(pages, device="cuda", dtype=torch.int32)
        q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        route = MobaRouter(rows, start, "cuda", retain=True, indexer="fp8_vector_pipe_row")
        for pitch, offset in ((2176, 0), (2192, 8), (2184, 0), (11776, 9216)):
            raw = torch.randint(0, 256, (pages, pitch), device="cuda", dtype=torch.uint8)
            cache = raw[:, offset : offset + 2176].view(pages, 16, 136)
            cache[:, :, 128:].random_(122, 134)
            for exponent in (122, 121, 133, 134):
                cache[table[1].long(), 14, 135] = exponent
                # Compare the joint packer with its separate-load fallback
                # on identical logical inputs. Both use the same K64 layout.
                route(q, cache.contiguous(), table, stage=1)
                expected = [route.work[i].clone() for i in (0, 2, 3)]
                route(q, cache, table, stage=1)
                for i, value in zip((0, 2, 3), expected):
                    assert torch.equal(route.work[i].view(torch.uint8), value.view(torch.uint8))
        r = MobaRouter(4096, 1044480, "cuda", indexer="fp8_vector_pipe_row")
        assert r.sort_keys.nbytes + r.work[5].nbytes == 288 << 20


def test_first_excluded_key():
    with torch.cuda.stream(torch.cuda.Stream()):
        q = torch.ones((4, 32, 256), dtype=torch.bfloat16, device="cuda")
        cache = torch.zeros((33, 16, 136), dtype=torch.uint8, device="cuda")
        cache[:, :, 128:] = 127
        cache[31, -1, :128] = 0x66
        pages = torch.arange(33, dtype=torch.int32, device="cuda")
        r = MobaRouter(4, 2048, "cuda", indexer="fp8_vector_pipe_row", retain=True)
        r(q, cache, pages)
        assert (r.blocks == 511).any(1).all()
        r(q, cache, pages, stage=1)
        r.blocks.fill_(-1)
        r(q, cache, pages, stage=2)
        assert (r.blocks == 511).any(1).all()


def test_balanced_row_tiles():
    """Exercise split and unsplit CTAs, a partial page, and the explicit-scale path."""
    torch.manual_seed(2718)
    with torch.cuda.stream(torch.cuda.Stream()):
        # (start, rows, tile, exceptional K exponent). Width is rounded to 128 keys.
        for start, rows, tile, exponent in [
            (0, 4096, 4096, None),
            (4096, 4096, 4096, None),
            (12288, 4096, 4096, None),
            (28672, 4096, 4096, 121),
            # Shared 64-key projection, partial consumer CTA at 24K,
            # and out-of-range K exponents bypassing both short kernels.
            (65536, 4096, 4096, 121),
            (77824, 4096, 4096, 134),
            (155648, 4096, 4096, 121),
            (258048, 4096, 4096, 134),
            (20480, 4096, 4096, None),
            (20480, 4096, 4096, 121),
            (0, 4096, 4096, 134),
            (20481, 4096, 4096, None),
            # Unequal panel intervals, direct-ID rows and short compressed
            # pages. Check both sides of the 48K/52K and 60K/64K dispatches.
            (16384, 4096, 4096, None),
            (32768, 4096, 4096, 121),
            (36864, 4096, 4096, None),
            (40960, 4096, 4096, 134),
            (45056, 4096, 4096, None),
            (49152, 4096, 4096, None),
            (53248, 4096, 4096, 121),
            (32769, 4096, 4096, None),
            (36864, 4096, 2048, None),
            (32768, 4096, 4096, 0),
            # A single high peak can clip all 16 detail bytes. Admit
            # its entire page to exact replay, masking partial pages.
            (32768, 4096, 4096, 134),
            (49152, 4096, 4096, 134),
            (126976, 4096, 4096, 134),
            (208896, 4096, 4096, 134),
            # Exact 16-bit prefix ties. The best 400 keys appear at the
            # end of the live region, including in a later replay chunk.
            (8192, 4096, 4096, 127),
            (8192, 4096, 4096, 121),
            (28672, 4096, 4096, 127),
            (28672, 4096, 4096, 134),
            (4096, 4096, 4096, 121),
            (8193, 4096, 4096, None),
            (8192, 4096, 4096, None),
            (24576, 4096, 4096, None),
            (28672, 4096, 4096, None),
            (32768, 4096, 4096, None),
            (57344, 4096, 4096, None),
            (57345, 4096, 4096, None),
            (57344, 4096, 4096, 134),
            (57344, 4096, 2048, None),
            (61440, 4096, 4096, None),
            (118221, 3072, 3072, None),
            (77824, 4096, 4096, None),
            (106496, 4096, 4096, None),
            (143360, 4096, 4096, None),
            (192512, 4096, 4096, None),
            # Close to a full wave, including the exact and just-over cases.
            (65536, 4096, 4096, None),
            (126976, 4096, 4096, None),
            (158720, 1024, 1024, None),
            (159232, 1024, 1024, None),
            (175431, 2048, 2048, None),
            (258048, 4096, 4096, None),
            (502379, 4096, 3072, None),
            # Ragged panel counts on both sides of the 256K switch.
            (258048, 4096, 1536, None),
            (258560, 4096, 1536, None),
            (261114, 4096, 3584, None),
            (380961, 4096, 2560, None),
            (520192, 4096, 4096, None),
            (520192, 4096, 2048, None),
            (629719, 1024, 1024, 134),
            (1044480, 4096, 4096, None),
        ]:
            pages = (start + rows + 63) // 64
            table = torch.randperm(pages, device="cuda", dtype=torch.int32)
            q = torch.randn(rows, 32, 256, device="cuda", dtype=torch.bfloat16)
            cache = torch.randint(256, (pages, 16, 136), device="cuda", dtype=torch.uint8)
            cache[:, :, 128:].random_(122, 134)
            if exponent is not None:
                cache[table[0].long(), 0, 128] = exponent
                if exponent == 134 and start in (32768, 126976):
                    cache[table[pages // 2].long(), 1, 128] = 134
            large_boundary = (start == 8192 and exponent in (127, 121)) or (
                start == 28672 and exponent in (127, 134)
            )
            if large_boundary:
                q.fill_(1)
                cache[:, :, 128:] = 127
                cache[:, :, :128] = 0
                live_pages = 60 if start == 8192 else 256
                cache[table[:live_pages].long(), :, :128] = 0x11
                cache[table[live_pages - 25 : live_pages].long(), :, 0] = 0x12
                cache[table[0].long(), 0, 128] = exponent
            if start in (36864, 61440) and tile == 4096:
                # The final partial page may contain the highest future key.
                q.fill_(1)
                cache[:, :, 128:] = 127
                cache[:, :, :128] = 0x11
                cache[table[start // 64 :].long(), :, :128] = 0x77

            ref = MobaRouter(rows, start, "cuda", retain=True, indexer="fp8_pipeline")
            ref(q, cache, table)
            expected = torch.topk(ref.scores, 511).values
            if large_boundary:
                assert (expected[:, 0] > expected[:, -1]).all()
            end = ref.positions[:, None] // 4
            valid = torch.arange(511, device="cuda")[None, :] < end
            for staged in (False, True):
                route = MobaRouter(rows, start, "cuda", indexer="fp8_vector_pipe_row", tile=tile, retain=staged)
                if staged:
                    route(q, cache, table, stage=1)
                    route.blocks.fill_(-2)
                ids, pos = route(q, cache, table, stage=2 if staged else 0)
                assert torch.equal(pos, ref.positions)
                assert torch.where(valid, (ids >= 0) & (ids < end), ids == -1).all()
                ordered = ids.sort().values
                assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
                selected = ref.scores.gather(1, ids.long().clamp_min(0)).masked_fill(~valid, -torch.inf)
                assert torch.equal(selected.sort(descending=True).values, expected)


def test_paired_row_replay():
    """Exercise the 4K split with reversed Q signs and a large cutoff tie."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = 4096
        query = torch.ones((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        query[:2048].neg_()
        table = torch.arange(64, device="cuda", dtype=torch.int32)
        cache = torch.full((64, 16, 136), 127, device="cuda", dtype=torch.uint8)
        keys = cache.view(-1, 136)[:, :128]
        keys.fill_(0x11)
        # 128.5 and 128 share the same high 16 bits. All 511 winners are
        # already visible at row 2048. A wrong Q panel reverses the order.
        keys[:511, 0] = 0x12
        route = MobaRouter(rows, 0, "cuda", tile=rows, retain=True, indexer="fp8_vector_pipe_row")
        gold = torch.arange(511, device="cuda", dtype=torch.int32)
        end = torch.arange(2048, device="cuda")[:, None] // 4
        for exponent in (127, 121):
            cache[:, :, 128:] = exponent
            route(query, cache, table, stage=1)
            route.blocks.fill_(-2)
            ids, _ = route(query, cache, table, stage=2)
            assert torch.equal(ids[:2048], torch.where(gold < end, gold, -1))
            assert torch.equal(ids[2048:].sort().values, gold.expand_as(ids[2048:]))


def test_row_winner_masks():
    """Fill every pair of a lane, including the partial 28K mask and its last two IDs."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = 4096
        q = torch.ones((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        for u in range(2, 13):
            width = u * 1024
            start = 4 * width - rows
            threads = 256 if u == 7 else 32 * u
            table = torch.arange(width // 16, device="cuda", dtype=torch.int32)
            cache = torch.full((len(table), 16, 136), 127, device="cuda", dtype=torch.uint8)
            # Lane zero contributes both halves of each pair. Every row
            # must include all visible high keys and the unique middle
            # key. Until the tail arrives, equal lower keys fill the gap.
            stripe = torch.arange(0, width, 2 * threads, device="cuda")
            high = torch.stack((stripe, stripe + 1), 1).flatten()
            other = [i for i in range(768) if i % (2 * threads) >= 2]
            n = 510 - high.numel()
            high = torch.cat((high, torch.tensor(other[:n], device="cuda")))
            middle = other[n]
            keys = cache.view(-1, 136)[:, :128]
            keys.fill_(0x11)
            keys[:768] = 0x22
            keys[middle] = 0x33
            keys[high] = 0x44
            end = (start + torch.arange(rows, device="cuda")) // 4
            expected = (high < end[:, None]).sum(1)
            route = MobaRouter(rows, start, "cuda", tile=rows, retain=True, indexer="fp8_vector_pipe_row")
            for exponent in (127, 134):
                cache[0, 0, 128] = exponent
                route(q, cache, table, stage=1)
                route.blocks.fill_(-2)
                ids, _ = route(q, cache, table, stage=2)
                ids = ids.long().sort().values
                assert (ids[:, 1:] > ids[:, :-1]).all()
                assert (ids[:, 0] >= 0).all() and (ids[:, -1] < end).all()
                selected = keys[:, 0].contiguous()[ids]
                assert torch.equal((selected == 0x44).sum(1), expected)
                assert (selected == 0x33).sum(1).eq(1).all()
                assert (selected >= 0x22).all()


def test_signed_row_window():
    """Force both radix retry paths, including a cutoff below masked zero."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = 4096
        q = torch.ones((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        for start in (4096, 28672):
            pages = (start + rows) // 64
            table = torch.arange(pages, device="cuda", dtype=torch.int32)
            cache = torch.full((pages, 16, 136), 127, device="cuda", dtype=torch.uint8)
            keys = cache.view(-1, 136)[:, :128]
            keys.fill_(0xCC)
            if start == 4096:
                # Only 510 positive keys. The last winner is the unique
                # least negative score, even with a partial final page.
                keys[:510] = 0x11
                keys[1023] = 0x99
                expected = list(range(510)) + [1023]
            else:
                # The first warp samples 64 keys out of each 512. Keep
                # all winners outside its sample to saturate the high bin.
                keys[64:320] = 0x77
                keys[640:895] = 0x77
                expected = list(range(64, 320)) + list(range(640, 895))
            route = MobaRouter(rows, start, "cuda", tile=rows, indexer="fp8_vector_pipe_row")
            ids, _ = route(q, cache, table)
            gold = torch.tensor(expected, device="cuda", dtype=ids.dtype)
            assert torch.equal(ids.sort().values, gold.expand_as(ids))


def test_row_rank_range():
    """High-magnitude FP16 ranks, unequal ties, and unsigned page IDs."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = 4096
        q = torch.ones((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        table = torch.arange(64, device="cuda", dtype=torch.int32)
        cache = torch.full((64, 16, 136), 133, device="cuda", dtype=torch.uint8)
        keys = cache.view(-1, 136)[:, :128]
        route = MobaRouter(rows, 0, "cuda", tile=rows, indexer="fp8_vector_pipe_row")
        # Large, distinct FP32 scores collapse into one binary16 bin.
        # The sign flips between calls. All winners are already visible.
        q[:, :, 0] = 0.125
        for sign in (1, -1):
            keys.fill_(0x77)
            if sign > 0:
                keys[511:, 0] = 0x76
            else:
                keys[:511, 0] = 0x76
            ids, _ = route(q * sign, cache, table)
            expected = torch.arange(511, device="cuda", dtype=ids.dtype)
            assert torch.equal(ids[2048:].sort().values, expected.expand_as(ids[2048:]))

        # Only the final four rows can see key 65534. Make it the
        # unique winner so a signed 16-bit temporary cannot pass.
        table = torch.arange(4096, device="cuda", dtype=torch.int32)
        cache = torch.randint(256, (4096, 16, 136), device="cuda", dtype=torch.uint8)
        cache[:, :, 128:] = 127
        cache[-1, -2, :128] = 0x77
        route = MobaRouter(rows, 258048, "cuda", tile=rows, indexer="fp8_vector_pipe_row")
        ids, _ = route(q, cache, table)
        assert (ids[-4:] == 65534).any(1).all()
        assert not (ids[:-4] == 65534).any()


def test_row_mixed_boundaries():
    """One row can overflow the list while its MMA partner still needs exact replay."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows, start = 4096, 12288
        pages = (start + rows) // 64
        rng = torch.Generator(device="cuda").manual_seed(711129)
        table = torch.randperm(pages, device="cuda", dtype=torch.int32, generator=rng)
        cache = torch.randint(256, (pages, 16, 136), generator=rng, device="cuda", dtype=torch.uint8)
        cache[:, :, 128:].random_(122, 134, generator=rng)
        query = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16, generator=rng)
        # Repeat a narrow dictionary to force multi-fragment boundaries.
        cache[8:] = cache[torch.arange(pages - 8, device="cuda") % 8].clone()
        # Leave some ordinary pairs. In the others force a full signed
        # cutoff on either the first or the second row of the pair.
        row = torch.arange(rows, device="cuda")
        query[(row % 48 < 8) | ((row % 48 >= 24) & (row % 48 < 32))] = 0
        ref = MobaRouter(rows, start, "cuda", retain=True, indexer="fp8_pipeline")
        route = MobaRouter(rows, start, "cuda", tile=rows, retain=True, indexer="fp8_vector_pipe_row")
        for exponent in (127, 134):
            cache[table[0].long(), 0, 128] = exponent
            ref(query, cache, table)
            gold = ref.scores.gather(1, ref.blocks.long()).sort(1).values
            for _ in range(2):
                route.blocks.fill_(-2)
                route(query, cache, table)
                ids = route.blocks.long().sort(1).values
                assert (ids[:, 1:] > ids[:, :-1]).all()
                assert (ids[:, 0] >= 0).all() and (ids[:, -1] < (start + row) // 4).all()
                assert torch.equal(ref.scores.gather(1, ids).sort(1).values, gold)


def test_row_paired_pages():
    """Poison replay counts before a streamed row meets a short list in the other half."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = 4096
        idx = torch.arange(rows, device="cuda")
        slot = idx % 256
        overflow = (slot == 0) | (slot == 9) | (slot == 34) | (slot == 42)
        rng = torch.Generator(device="cuda").manual_seed(183711)
        for multiple in (9, 16, 17, 33, 49, 64, 65, 129, 256):
            pages = multiple * 64
            start = multiple * rows - rows
            cache = torch.randint(256, (pages, 16, 136), device="cuda", dtype=torch.uint8, generator=rng)
            cache[:, :, 128:].random_(122, 130, generator=rng)
            table = torch.randperm(pages, device="cuda", dtype=torch.int32, generator=rng)
            q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16, generator=rng)
            q[overflow] = 0
            ref = MobaRouter(rows, start, "cuda", retain=True, indexer="fp8_pipeline")
            route = MobaRouter(rows, start, "cuda", tile=rows, retain=True, indexer="fp8_vector_pipe_row")
            for exponent in (127, 134):
                cache[table[0].long(), 0, 128] = exponent
                ref(q, cache, table)
                gold = ref.scores.gather(1, ref.blocks.long()).sort(1).values
                route(q, cache, table, stage=1)
                for stale in (41, -1):
                    route.work[-1].fill_(stale)
                    route.blocks.fill_(-2)
                    route(q, cache, table, stage=2)
                    ids = route.blocks.long().sort(1).values
                    assert (ids[:, 1:] > ids[:, :-1]).all()
                    assert (ids[:, 0] >= 0).all() and (ids[:, -1] < (start + idx) // 4).all()
                    assert torch.equal(ref.scores.gather(1, ids).sort(1).values, gold)


def test_row_stream_merge():
    """Skip tied chunks, merge late winners, then skip the partial tail."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows, pages = 4096, 264 * 16
        q = torch.ones((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        cache = torch.full((pages, 16, 136), 0x22, device="cuda", dtype=torch.uint8)
        cache[:, :, 128:] = 127
        table = torch.arange(pages, device="cuda", dtype=torch.int32)
        # The tied pages exceed the candidate buffer. Split the winners
        # across two nonadjacent chunks and cross the 16-bit key boundary.
        winners = torch.cat((torch.arange(256), 65536 + torch.arange(255))).to("cuda")
        cache.view(-1, 136)[winners, :128] = 0x55
        router = MobaRouter(rows, pages * 64 - rows, "cuda", indexer="fp8_vector_pipe_row", tile=rows)
        for exponent in (127, 121):
            cache[32, 0, 128] = exponent
            ids, _ = router(q, cache, table)
            assert torch.equal(ids.sort(1).values, winners.int().expand(rows, -1))


def test_row_page_distance():
    """The last admitted page can match the cutoff exactly in any byte lane."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = 4096
        q = torch.ones((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        for length in (36, 48, 52, 64, 68, 132, 196, 256):
            pages = length * 16
            start = length * 1024 - rows
            table = torch.arange(pages, device="cuda", dtype=torch.int32)
            cache = torch.full((pages, 16, 136), 0xEE, device="cuda", dtype=torch.uint8)
            cache[:, :, 128:] = 127
            router = MobaRouter(rows, start, "cuda", indexer="fp8_vector_pipe_row", tile=rows)
            # One winner per visible page. Other keys include a large
            # negative score and three distances around the clip boundary.
            page = torch.arange(511, device="cuda")
            col = page % 16
            cache[page, col, :128] = 0x66
            for d in (1, 2, 3):
                cache[page, (col + d) % 16, :128] = 0x22
            cache[page, (col + 1) % 16, :4] = 0x33
            cache[page, (col + 2) % 16, :2] = 0x33
            expected = (page * 16 + col).int().expand(rows, -1)
            for explicit in (False, True):
                if explicit:
                    # Force the explicit-scale path with a negative key.
                    cache[0, 15, 128] = 89
                ids, _ = router(q, cache, table)
                assert torch.equal(ids.sort(dim=1).values, expected)
                counts = router.work[6].flatten()[: rows * 4354].view(rows, 4354)[:, 257]
                assert (counts == 0).all()


def test_row_bin_scatter():
    """Select all or part of a cutoff bin spread across every byte position."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = 4096
        q = torch.ones((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        for length in (32, 36, 48, 52, 68, 132, 196, 256, 260, 384, 516, 772, 1024):
            pages = length * 16
            start = length * 1024 - rows
            table = torch.arange(pages, device="cuda", dtype=torch.int32)
            cache = torch.zeros((pages, 16, 136), device="cuda", dtype=torch.uint8)
            cache[:, :, 128:] = 127
            r = MobaRouter(rows, start, "cuda", indexer="fp8_vector_pipe_row", tile=rows)
            # Every selected key is visible at row zero. The maximum of the
            # first 316 pages is higher than the cutoff but below its clip limit.
            for total in (511, 527):
                seq = torch.arange(total, device="cuda")
                groups = min(512, start // 64)
                page = seq % groups
                if length == 384:
                    # A zero prefix must not send every other page to the
                    # highest bin. A full replay would clear the tie count.
                    cache[4:, :, :128] = 0x22
                    page = (seq + 1) * 8
                elif length > 256:
                    # Keep the pilot sample, then spread winners and ties across
                    # all strips, including key IDs that exceed 16 bits.
                    page = torch.where(page < 4, page, page * (start // 64) // groups)
                col = (seq + seq // groups) % 16
                target = page * 16 + col
                cache[page, col, :128] = 0x33
                cache[page[:316], col[:316], :128] = 0x44
                # The last 16 candidates win by less than one prefix step.
                if total > 511:
                    cache[page[-16:], col[-16:], 0] = 0x34
                ids, _ = r(q, cache, table)
                ordered = ids.sort(dim=1).values
                assert (ordered[:, 1:] > ordered[:, :-1]).all()
                assert torch.isin(ids, target).all()
                required = torch.cat((target[:316], target[-16:]))
                positions = torch.searchsorted(ordered, required.expand(rows, -1).contiguous())
                assert (positions < 511).all()
                assert (ordered.gather(1, positions) == required).all()
                if length >= 36:
                    counts = r.work[6].flatten()[: rows * 4354].view(rows, 4354)[:, 257]
                    assert (counts == (0 if total == 511 else total - 316)).all()


def test_winner_store_loop_comments():
    from deep_gemm.utils.paged_mqa_moba_logits import _winner_stores

    # HGCC and the compatibility driver can print different loop comments
    # for the same verified selector. Only an immediate BLZD may match.
    label = "s.blksyn\ntsm.atm.add.u32.rtn\nBB186_621: ; %while.body\n"
    body = "\tv.blzd.b32\tvreg10, vreg8\n\tsimt.rcbr.t\n"
    direct = _winner_stores(label + body, 32, 64)
    assert direct.count("vmem.st.b32") == 32
    annotated = label + "    ; =>This Inner Loop Header: Depth=1\n" + body
    assert _winner_stores(annotated, 32, 64) == direct
    changed = label + "\ts.nop\n" + body
    assert _winner_stores(changed, 32, 64) == changed


def test_moba_compile_only():
    """The regular JIT warm-up must not even clear the scale guard or histogram."""
    for rows, start in ((1, 65535), (64, 4032)):
        route = MobaRouter(rows, start, "cuda", tile=64, indexer="fp8_vector_pipe_row")
        q = torch.zeros((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        cache = torch.zeros(((start + rows) // 64, 16, 136), device="cuda", dtype=torch.uint8)
        pages = torch.arange(len(cache), device="cuda", dtype=torch.int32)
        for buf in route.work:
            buf.view(torch.uint8).fill_(0x5a)
        previous = deep_gemm.get_compile_mode()
        try:
            deep_gemm.set_compile_mode(1)
            route(q, cache, pages)
        finally:
            deep_gemm.set_compile_mode(previous)
        assert all(bool((buf.view(torch.uint8) == 0x5a).all()) for buf in route.work)
        if previous == 0:
            _, positions = route(q, cache, pages)
            assert torch.equal(positions, torch.arange(start, start + rows, device="cuda", dtype=torch.int32))



def test_workspace_validation():
    """Reject malformed direct dispatches before indexing the paged cache."""
    from unittest import TestCase

    route = MobaRouter(128, 0, "cuda", tile=64, indexer="fp8_vector_pipe_row")
    q = torch.zeros((128, 32, 256), dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((2, 16, 136), dtype=torch.uint8, device="cuda")
    pages = torch.arange(2, dtype=torch.int32, device="cuda")
    check = TestCase()
    with check.assertRaisesRegex(RuntimeError, "retained workspace"):
        route(q, cache, pages, stage=1)
    with check.assertRaisesRegex(RuntimeError, "invalid MoBA indexer"):
        route.op(q, cache, pages, route.work, 0, 64, 0, True, -1)
    for i in (5, 6):
        work = list(route.work)
        buf = work[i]
        work[i] = torch.empty(buf.numel() + 1, dtype=buf.dtype, device=buf.device)[1:]
        with check.assertRaisesRegex(RuntimeError, "alignment"):
            route.op(q, cache, pages, work, 0, 64, 0, True, route.indexer)


def test_paged_mqa_moba_logits_topk_replay():
    """Exercise both public APIs on one non-default stream and replay with new scales."""
    torch.manual_seed(219)
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows, start, tile in [(4, 65531, 0), (529, 65532, 512), (4096, 12288, 0), (4096, 61440, 4096)]:
            pages = (start + rows + 63) // 64
            q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
            raw = torch.randint(0, 256, (pages, 11776), device="cuda", dtype=torch.uint8)
            cache = raw[:, 9216:11392].view(pages, 16, 136)
            cache[..., 128:].random_(122, 134)
            table = torch.randperm(pages, device="cuda", dtype=torch.int32)
            args = (q, cache, table, start)

            def run():
                return (deep_gemm.fp8_fp4_paged_mqa_moba_logits(*args),
                        deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk(*args, tile_size=tile))

            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                scores, (ids, positions) = run()
            for exponent in (127, 121, 134):
                cache[..., 128] = exponent
                graph.replay()
                assert scores.shape == (rows, (start + rows - 1) // 4)
                assert (positions == torch.arange(start, start + rows, device="cuda")).all()
                assert ((ids >= 0) & (ids < positions[:, None] // 4)).all()
                ordered = ids.sort(dim=1).values
                assert (ordered[:, 1:] > ordered[:, :-1]).all()
                future = torch.arange(scores.size(1), device="cuda")[None, :] >= positions[:, None] // 4
                assert torch.isneginf(scores[future]).all()
                actual = scores.gather(1, ids.long()).sort(1, descending=True).values
                assert torch.equal(actual, scores.topk(511).values)


def test_paged_mqa_moba_logits_tile_tail():
    # The last three queries must stay on the prefill path. A zero-length
    # history at the beginning and a full TopK at the end share one cache.
    torch.manual_seed(220)
    rows = 4099
    q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
    cache = torch.randint(0, 256, (65, 16, 136), device="cuda", dtype=torch.uint8)
    cache[..., 128:].random_(124, 131)
    table = torch.randperm(65, device="cuda", dtype=torch.int32)
    scores = deep_gemm.fp8_fp4_paged_mqa_moba_logits(q, cache, table, 0)
    assert scores.shape == (rows, 1024)
    for tile in (64, 4096):
        ids, pos = deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk(q, cache, table, 0, tile_size=tile)
        assert torch.equal(pos, torch.arange(rows, device="cuda", dtype=torch.int32))
        assert torch.equal((ids >= 0).sum(1), (pos // 4).clamp_max(511))
        assert ((ids == -1) | ((ids >= 0) & (ids < pos[:, None] // 4))).all()
        chosen = scores.gather(1, ids.clamp_min(0).long()).masked_fill(ids == -1, -torch.inf)
        assert torch.equal(chosen.sort(1, descending=True).values, scores.topk(511).values)


def test_paged_mqa_moba_logits_contract():
    from unittest import TestCase

    check = TestCase()
    q = torch.zeros((8, 32, 256), device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros((2, 16, 136), device="cuda", dtype=torch.uint8)
    table = torch.arange(2, device="cuda", dtype=torch.int32)
    for op in (deep_gemm.fp8_fp4_paged_mqa_moba_logits, deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk):
        for args in [(q[..., :128], cache, table, 64), (q.float(), cache, table, 64),
                     (q, cache[:, :, :128], table, 64), (q, cache, table[:1], 64),
                     (q, cache, table.long(), 64), (q, cache, table, -1)]:
            with check.assertRaises(RuntimeError):
                op(*args)
    with check.assertRaises(RuntimeError):
        deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk(q, cache, table, 64, tile_size=65)
    scores = deep_gemm.fp8_fp4_paged_mqa_moba_logits(q[:1], cache, table, 0)
    assert scores.shape == (1, 0)


def test_ragged_moba_decode():
    # More than one group of 32 rows. Include shared prefixes, empty
    # requests, zero visible keys, a partial tail and the exact limit.
    torch.manual_seed(188)
    m = 1 << 20
    starts = [0, 37, m, 10 * m - 1, 5 * m + 4, 4 * m - 1, 65539, 2047] + [i * 1009 for i in range(32)]
    lengths = [1, 0, 2, 1, 4, 3, 2, 3] + [1] * 32
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    pages = 10 * m // 64
    cache = torch.randint(256, (pages, 16, 136), device="cuda", dtype=torch.uint8)
    cache[..., 128:].random_(122, 134)
    q = torch.randn(offsets[-1], 32, 256, dtype=torch.bfloat16, device="cuda")
    table = torch.full((len(starts), pages + 1), -1, device="cuda", dtype=torch.int32)[:, 1:]
    order = torch.randperm(pages, dtype=torch.int32, device="cuda")
    for b, (start, n) in enumerate(zip(starts, lengths)):
        count = (start + n + 63) // 64
        table[b, :count] = order.roll(b * 3)[:count]
    ids, pos = deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk_ragged(q, cache, table, offsets, starts)
    for b, (start, n) in enumerate(zip(starts, lengths)):
        if n:
            rows = slice(offsets[b], offsets[b + 1])
            _check_sharded_logits(q[rows], cache, table[b], start, ids[rows], pos[rows])


def _check_sharded_logits(q, cache, table, start, ids, pos):
    assert torch.equal(pos, torch.arange(start, start + len(q), device=q.device))
    limit = pos // 4
    assert torch.equal(ids >= 0, torch.arange(511, device=q.device)[None] < limit[:, None])
    assert ((ids == -1) | ((ids >= 0) & (ids < limit[:, None]))).all()
    x = ids.sort(1).values
    assert ((x[:, 1:] > x[:, :-1]) | (x[:, 1:] == -1)).all()
    # Use the whole request so a late E8M0 outlier also affects earlier tiles.
    scores = deep_gemm.fp8_fp4_paged_mqa_moba_logits(q, cache, table, start)
    if scores.shape[1] == 0:
        return
    take = ids[:, :min(511, scores.shape[1])]
    values = scores.gather(1, take.clamp_min(0).long()).masked_fill(take < 0, -torch.inf)
    assert torch.equal(values.sort(1, descending=True).values, scores.topk(take.shape[1]).values)


def test_decode_shard_replay():
    # A full slab, a one-key tail and a finished request share the same
    # launch. Replay with signed ties to exercise the exact carry path.
    m = 1 << 20
    starts = [3 * m - 1, 2 * m + 4, 2 * m - 1, m + 4, 2043, 0]
    rows = len(starts)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.manual_seed(123)
        q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
        cache = torch.randint(256, (3 * m // 64, 16, 136), device="cuda", dtype=torch.uint8)
        cache[..., 128:].random_(122, 134)
        table = torch.full((rows, len(cache) + 1), -1, dtype=torch.int32, device="cuda")[:, 1:]
        for i, start in enumerate(starts):
            n = (start + 64) // 64
            table[i, :n] = torch.arange(n, dtype=torch.int32, device="cuda")
        route = RaggedMobaRouter(list(range(rows + 1)), starts, "cuda")
        route(q, cache, table)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            ids, pos = route(q, cache, table)
        for levels in (None, (4, 3, 2), (10, 10, 9), (1, 1, 1), (2, 3, 4)):
            if levels:
                q.zero_()
                q[:, :, 0] = 1
                cache[..., 128:] = 127
                for slab, level in zip(cache.chunk(3), levels):
                    slab[..., 0] = level
            graph.replay()
            for i, start in enumerate(starts):
                row = slice(i, i + 1)
                _check_sharded_logits(q[row], cache, table[i], start, ids[row], pos[row])
    stream.synchronize()


def test_ragged_moba_prefill():
    torch.manual_seed(189)
    m = 1 << 20
    offsets, starts = [0, 17, 530, 530, 531, 536], [31, 2 * m - 513, 0, 4097, m - 3]
    q = torch.randn(offsets[-1], 32, 256, dtype=torch.bfloat16, device="cuda")
    cache = torch.randint(256, (m // 32, 16, 136), device="cuda", dtype=torch.uint8)
    cache[..., 128:].random_(122, 134)
    table = torch.stack([torch.randperm(len(cache), dtype=torch.int32, device="cuda") for _ in starts])
    router = RaggedMobaRouter(offsets, starts, "cuda", tile=512)
    for explicit in (False, True):
        if explicit:
            cache[table[1, -1], 0, 128] = 121
            q[17].zero_()
        ids, pos = router(q, cache, table)
        for b, start in enumerate(starts):
            rows = slice(offsets[b], offsets[b + 1])
            if len(q[rows]):
                _check_sharded_logits(q[rows], cache, table[b], start, ids[rows], pos[rows])
    dense = deep_gemm.fp8_fp4_paged_mqa_moba_logits_ragged(q, cache, table, offsets, starts)
    assert dense[2].shape == (0, 0)
    assert dense[1].shape == (513, (2 * m - 1) // 4)
    assert dense[1][0, starts[1] // 4:].isneginf().all()
    for b in (0, 3, 4):
        q_b = q[offsets[b]:offsets[b + 1]]
        assert torch.equal(dense[b], deep_gemm.fp8_fp4_paged_mqa_moba_logits(q_b, cache, table[b], starts[b]))

    # A separate scalar entry must also accept a query crossing 1M.
    out = deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk(q[:5], cache, table[0], m - 3)
    _check_sharded_logits(q[:5], cache, table[0], m - 3, *out)
    cache[table[0, m // 64], 0, 128] = 121
    single = MobaRouter(520, m - 512, "cuda", indexer="fp8_vector_pipe_row")
    _check_sharded_logits(q[:520], cache, table[0], m - 512, *single(q[:520], cache, table[0]))


def test_shard_cutoff_replay():
    # Mark a few columns in each slab. Their scores share one high half
    # but differ in the low bits. The later slabs must displace older IDs.
    torch.manual_seed(190)
    m, rows = 1 << 20, 512
    q = torch.randn(rows, 32, 256, device="cuda", dtype=torch.bfloat16)
    q[:3].zero_()
    q[0, :, :32] = 1
    q[0, :, 32] = 1 / 64
    q[1, :, :32] = -1
    table = torch.randperm(5 * m // 64, device="cuda", dtype=torch.int32)
    cache = torch.randint(256, (len(table), 16, 136), device="cuda", dtype=torch.uint8)
    cache[..., 128:].random_(122, 134)
    cache[..., 128:130] = 127
    start = 5 * m - rows
    route = MobaRouter(rows, start, "cuda", indexer="fp8_vector_pipe_row")
    # Exercise both a deferred tail and an overflow before the final slab.
    for count, explicit in ((165, False), (366, False), (165, True)):
        if explicit:
            # Force explicit K32 replay without changing the marked scores.
            cache[table[0].long(), 0, 133] = 121
        cache[..., :16] = 0x11
        cache[..., 16] = 0
        for slab in range(5):
            col = torch.arange(count, device="cuda") * 149 + 1739 + slab * 29
            page = table[slab * (m // 64) + col // 16].long()
            cache[page, col % 16, :16] = 0x22
            cache[page, col % 16, 16] = slab + 1
        ids, pos = route(q, cache, table)
        _check_sharded_logits(q[:8], cache, table, start, ids[:8], pos[:8])
        assert (ids[0] >= m).sum().item() == count


def test_shard_pipeline():
    torch.manual_seed(731)
    m, rows = 1 << 20, 4096
    start = 3 * m - rows
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q = torch.randn(rows, 32, 256, device="cuda", dtype=torch.bfloat16)
        table = torch.randperm(3 * m // 64, device="cuda", dtype=torch.int32)[None]
        cache = torch.randint(256, (table.numel(), 16, 136), device="cuda", dtype=torch.uint8)
        cache[..., 128:].random_(122, 134)
        route = RaggedMobaRouter([0, rows], [start], "cuda", tile=rows)
        route(q, cache, table)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            ids, pos = route(q, cache, table)
        for trial in range(6):
            if trial == 1:
                # A hotter third slab overfills the previous prefix filter.
                cache[..., 128:] = 122
                cache[table[0, 2 * m // 64:].long(), :, 128:] = 133
            elif trial == 2:
                # Place the outlier on the last page visible to both
                # reference slices. It must also change the first shard.
                cache[table[0, start // 64 - 1].long(), 0, 128] = 121
            elif trial == 4:
                # Only the first gather sees this invalid exponent.
                cache[table[0, m // 64 - 1].long(), 15, 135] = 134
            elif trial in (3, 5):
                cache[..., 128:].random_(122, 134)
                q.normal_()
            graph.replay()
            for i in (0, rows - 16):
                _check_sharded_logits(q[i:i + 16], cache, table[0], start + i, ids[i:i + 16], pos[i:i + 16])
    stream.synchronize()


def test_moba_shard_contract():
    from unittest import TestCase

    check = TestCase()
    m = 1 << 20
    for offsets, starts in [([0], []), ([1, 2], [0]), ([0, 0], [0]), ([0, 1], [10 * m]),
                            ([0, 1, 0], [0, 0]), ([0, 1], [-1]), ([0, 1], [1, 2])]:
        with check.assertRaises(RuntimeError):
            RaggedMobaRouter(offsets, starts, "cuda")
    q = torch.zeros((5, 32, 256), device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros((2, 16, 136), device="cuda", dtype=torch.uint8)
    table = torch.zeros((2, 2), device="cuda", dtype=torch.int32)
    plan = RaggedMobaRouter([0, 1, 5], [0, 64], "cuda")
    for bad in (table[:, :1], table.long(), table[:1], table.T):
        with check.assertRaises(RuntimeError):
            plan(q, cache, bad)
    with check.assertRaises(RuntimeError):
        plan(q[:4], cache, table)
    for rows in (1, 4096):
        plans = [MobaRouter(rows, k * m - rows, "cuda", indexer="fp8_vector_pipe_row") for k in (2, 10)]
        assert plans[0].workspace_bytes == plans[1].workspace_bytes


def _stable_reference(q, cache, pages, start):
    scores = deep_gemm.fp8_fp4_paged_mqa_moba_logits(q, cache, pages, start)
    expected = torch.full((len(q), 511), -1, dtype=torch.int32, device=q.device)
    top = scores.argsort(dim=1, descending=True, stable=True)[:, :511]
    expected[:, :top.size(1)] = top
    pos = torch.arange(start, start + len(q), dtype=torch.int32, device=q.device)
    expected.masked_fill_(torch.arange(511, device=q.device) >= pos[:, None] // 4, -1)
    return expected, pos


def test_moba_stable_topk():
    torch.manual_seed(301)
    m = 1 << 20
    rows, start = 67, m + 63
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
    q[0].zero_()
    q[1].fill_(-1)
    q[2].fill_(1)
    pages = torch.randperm((start + rows + 63) // 64, device="cuda", dtype=torch.int32)
    # Exercise the 8-byte aligned K gather and ties across a shard boundary.
    cache = torch.randint(256, (len(pages), 2184), device="cuda", dtype=torch.uint8)
    cache = cache[:, 8:].view(-1, 16, 136)
    cache[..., :128].bitwise_and_(119)
    cache[..., 128:].random_(122, 134)
    for explicit in (False, True):
        if explicit:
            cache[pages[-1].long(), 0, 129] = 121
        ids, pos = deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk(q, cache, pages, start, tile_size=64, sorted=True)
        ref, positions = _stable_reference(q, cache, pages, start)
        assert torch.equal(pos, positions) and torch.equal(ids, ref)
        assert torch.equal(ids[0], torch.arange(511, device=q.device))
    table = pages[None].expand(3, -1)
    ids, pos = deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk_ragged(
        q, cache, table, [0, 4, 4, rows], [start, 0, 0], sorted=True)
    for part, offset in ((slice(0, 4), start), (slice(4, rows), 0)):
        ref, positions = _stable_reference(q[part], cache, pages, offset)
        assert torch.equal(ids[part], ref) and torch.equal(pos[part], positions)


def test_moba_dynamic_replay():
    torch.manual_seed(156)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        limit = 2 * (1 << 20) + 128
        cache = torch.randint(256, (limit // 64, 16, 136), dtype=torch.uint8, device="cuda")
        cache[..., 128:].random_(122, 134)
        table = torch.stack([torch.randperm(len(cache), device="cuda", dtype=torch.int32) for _ in range(3)])
        for cap, max_q in ((12, 4), (85, 80)):
            q = torch.randn(cap, 32, 256, device="cuda", dtype=torch.bfloat16)
            route = DynamicMobaRouter(cap, 3, limit, q.device, max_query_len=max_q, tile=64)
            cu = torch.tensor([0, 1, 3, 7], device=q.device, dtype=torch.int32)
            starts = torch.tensor([7, 4096, 8187], device=q.device, dtype=torch.int32)
            slots = torch.tensor([0, 2, 1], device=q.device, dtype=torch.int32)
            def run():
                return route(q, cache, table, cu, starts, request_indices=slots)
            run()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                ids, pos = run()
            for counts, bases, order in [
                ([4, 0, 1], [limit - 4, 0, 0], [2, 1, 0]),
                ([0, 0, 0], [0, 0, 0], [0, 1, 2]),
                ([1, max_q, 3], [4111, (1 << 20) - 1, 7], [1, 0, 2]),
                ([4, 3, 1], [8187, 8188, limit - 1], [0, 2, 1]),
            ]:
                offsets = [0, counts[0], counts[0] + counts[1], sum(counts)]
                for dst, values in ((cu, offsets), (starts, bases), (slots, order)):
                    dst.copy_(dst.new_tensor(values))
                q.normal_()
                q[0].zero_()
                table.copy_(table.roll(17, dims=1))
                g.replay()
                assert (ids[offsets[-1]:] == -1).all() and (pos[offsets[-1]:] == -1).all()
                for b in range(3):
                    if not counts[b]:
                        continue
                    part = slice(offsets[b], offsets[b + 1])
                    ref, expected = _stable_reference(q[part], cache, table[order[b]], bases[b])
                    assert torch.equal(pos[part], expected) and torch.equal(ids[part], ref)
    stream.synchronize()


def test_moba_dynamic_full_tile():
    # Replay the same balanced grid on empty, short and dense spans.
    device = torch.device("cuda")
    q = torch.randn(520, 32, 256, dtype=torch.bfloat16, device=device)
    cache = torch.randint(256, (1024, 16, 136), device=device, dtype=torch.uint8)
    cache[..., 128:].random_(122, 134)
    pages = torch.arange(1024, device=device, dtype=torch.int32).repeat(2, 1)
    starts = torch.tensor([65024, 8192], device=device, dtype=torch.int32)
    offsets = torch.tensor([0, 512, 516], device=device, dtype=torch.int32)
    router = DynamicMobaRouter(len(q), 2, 65536, device, max_query_len=512)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        router(q, cache, pages, offsets, starts)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            ids, pos = router(q, cache, pages, offsets, starts)
        for a, b, exponent in [(0, 0, 127), (1, 4, 127), (512, 1, 127), (0, 33, 120), (17, 0, 127)]:
            cache[0, 0, 128] = exponent
            offsets.copy_(offsets.new_tensor([0, a, a + b]))
            graph.replay()
            assert (ids[a + b:] == -1).all() and (pos[a + b:] == -1).all()
            for i, (begin, end, start) in enumerate([(0, a, 65024), (a, a + b, 8192)]):
                if begin == end:
                    continue
                ref, positions = _stable_reference(q[begin:end], cache, pages[i], start)
                assert torch.equal(ids[begin:end], ref) and torch.equal(pos[begin:end], positions)
    stream.synchronize()


def test_moba_anchor_reuse():
    torch.manual_seed(912)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q = torch.randn(8, 32, 256, device="cuda", dtype=torch.bfloat16)
        cache = torch.randint(256, (256, 16, 136), device="cuda", dtype=torch.uint8)
        cache[..., 128:].random_(122, 134)
        pages = torch.stack([torch.randperm(256, device=q.device, dtype=torch.int32) for _ in range(2)])
        def vec(*items):
            return torch.tensor(items, dtype=torch.int32, device=q.device)
        route = DynamicMobaRouter(8, 2, 16384, q.device, max_query_len=4)
        cu, starts, slots = vec(0, 4, 8), vec(8188, 10), vec(1, 0)
        save, reuse = vec(3, 5), vec(0, 0)
        def run():
            return route(q, cache, pages, cu, starts, request_indices=slots, anchor_rows=save, reuse=reuse)
        run()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            ids, pos = run()
        g.replay()
        history = route.history.clone()
        for b, row in enumerate([3, 5]):
            ref, _ = _stable_reference(q[4 * b:4 * b + 4], cache, pages[1 - b], [8188, 10][b])
            assert torch.equal(history[1 - b, 1:], ref[row % 4])
            assert history[1 - b, 0] == pos[row]
        saved = DynamicMobaRouter(8, 2, 16384, q.device, max_query_len=4, history=route.history)
        starts.copy_(vec(8191, 11))
        saved.reuse_anchors(cu, starts, request_indices=slots)
        fast = torch.cuda.CUDAGraph()
        with torch.cuda.graph(fast, stream=stream):
            reused, positions = saved.reuse_anchors(cu, starts, request_indices=slots)
        save.fill_(-1)
        reuse.fill_(1)
        slots.copy_(vec(0, 1))
        q.zero_()
        for delta in (0, 1, 9, 2048):
            starts.copy_(vec(11 + delta, 8191 + delta))
            g.replay()
            fast.replay()
            assert torch.equal(history, route.history)
            assert torch.equal(reused, ids) and torch.equal(positions, pos)
            for b, origin in enumerate([11, 8191]):
                for j in range(4):
                    n = (origin + delta + j) // 4
                    add = min(511, n - origin // 4)
                    keep = min(511 - add, origin // 4)
                    row = ids[b * 4 + j]
                    assert torch.equal(row[:keep], history[b, 1:1 + keep])
                    assert torch.equal(row[keep:keep + add], torch.arange(n - add, n, device=q.device))
                    assert (row[keep + add:] == -1).all()
        # Rollback in the same block and slot invalidation cannot use stale IDs.
        starts.copy_(vec(10, 8192))
        route.reset(vec(1))
        fast.replay()
        assert (positions == -1).all() and (reused == -1).all()
        g.replay()
        for b, start in enumerate([10, 8192]):
            part = slice(4 * b, 4 * b + 4)
            ref, expected = _stable_reference(q[part], cache, pages[b], start)
            assert torch.equal(ids[part], ref) and torch.equal(pos[part], expected)
        starts.copy_(vec(30, 8200))
        fast.replay()
        assert (positions == -1).all() and (reused == -1).all()
        # A rollback must also invalidate a slot when reuse was disabled.
        route.history.copy_(history)
        starts.copy_(vec(10, 8191))
        reuse.zero_()
        g.replay()
        starts.copy_(vec(30, 8200))
        fast.replay()
        assert (positions[:4] == -1).all() and (positions[4:] >= 0).all()
    stream.synchronize()


def test_moba_dynamic_contract():
    from unittest import TestCase
    check = TestCase()
    for args in ((0, 1, 64), (1, 0, 64), (4, 1, (10 << 20) + 1)):
        with check.assertRaises(RuntimeError):
            DynamicMobaRouter(*args, "cuda")
    route = DynamicMobaRouter(4, 1, 64, "cuda")
    cu = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
    start = torch.tensor([0], dtype=torch.int32, device="cuda")
    for bad in (cu.long(), cu.cpu(), cu[:1], cu[None]):
        with check.assertRaises(RuntimeError):
            route.reuse_anchors(bad, start)
    with check.assertRaises(RuntimeError):
        route.reuse_anchors(cu, start, request_indices=cu)



def test_moba_ordered_prefixes():
    torch.manual_seed(516)
    q = torch.randn(193, 32, 256, dtype=torch.bfloat16, device="cuda")
    q[0].zero_()
    q[1].fill_(-1)
    q[-1].fill_(1)
    cache = torch.randint(256, (1024, 16, 136), dtype=torch.uint8, device=q.device)
    cache[..., 128:].random_(122, 134)
    pages = torch.randperm(len(cache), dtype=torch.int32, device=q.device)
    # Exercise 24-bit prefixes, the page-window transition, an odd
    # query tail and explicit K32 replay with a nonzero tile offset.
    for end in (4096, 19473, 61439, 65536):
        start = end - len(q)
        for scale in (127, 121):
            cache[pages[0].long(), 1, 133] = scale
            ids, pos = deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk(
                q, cache, pages, start, tile_size=128, sorted=True)
            ref, positions = _stable_reference(q, cache, pages, start)
            assert torch.equal(ids, ref) and torch.equal(pos, positions)


def test_moba_ordered_shard_overflow():
    torch.manual_seed(517)
    m = 1 << 20
    rows = 9
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
    q[1].zero_()
    q[4].fill_(1)
    q[-1].fill_(-1)
    end = 2 * m + 1551
    cache = torch.randint(256, ((end + 63) // 64, 16, 136), dtype=torch.uint8, device=q.device)
    cache[..., 128:].random_(122, 134)
    pages = torch.arange(len(cache), dtype=torch.int32, device=q.device)
    # A plateau on a later shard saturates the shortlist for one sign
    # but leaves the earlier candidates intact for the opposite sign.
    plateau = cache[m // 64:2 * m // 64]
    plateau[..., :128].fill_(0x77)
    plateau[..., 128:].fill_(133)
    for scale in (127, 121):
        cache[-1, 0, 128] = scale
        ids, pos = deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk(q, cache, pages, end - rows, sorted=True)
        ref, positions = _stable_reference(q, cache, pages, end - rows)
        assert torch.equal(ids, ref) and torch.equal(pos, positions)


if __name__ == "__main__":
    test_moba_ordered_prefixes()
    test_moba_ordered_shard_overflow()
    test_moba_stable_topk()
    test_moba_dynamic_replay()
    test_moba_dynamic_full_tile()
    test_moba_anchor_reuse()
    test_moba_dynamic_contract()
    test_ragged_moba_decode()
    test_decode_shard_replay()
    test_ragged_moba_prefill()
    test_moba_shard_contract()
    test_shard_cutoff_replay()
    test_shard_pipeline()
    test_q8k4()
    test_group_boundary_ties()
    test_decode_high_bucket()
    test_small_query_scales()
    test_decode_cutoff()
    test_fp8_indexers()
    test_fp8_group_scales_and_replay()
    test_fused_shortlist_replay()
    test_pipeline_replay()
    test_compact_replay()
    test_gather_padding_and_scales()
    test_first_excluded_key()
    test_paired_row_replay()
    test_row_winner_masks()
    test_signed_row_window()
    test_balanced_row_tiles()
    test_row_rank_range()
    test_row_bin_scatter()
    test_row_mixed_boundaries()
    test_row_paired_pages()
    test_row_stream_merge()
    test_row_page_distance()
    test_winner_store_loop_comments()
    test_workspace_validation()
    test_paged_mqa_moba_logits_topk_replay()
    test_paged_mqa_moba_logits_tile_tail()
    test_paged_mqa_moba_logits_contract()


def test_causal_span_flat_topk():
    # Force replay across a long tie, then a negative cutoff. Early tiles
    # share the pitch of the last one. Appends use a partial replay grid.
    with torch.cuda.stream(torch.cuda.Stream()):
        for length, rows in [(8192, 8192), (16384, 16384), (32768, 32768), (4096, 128),
                             (8192, 512), (16384, 1024), (32768, 128), (65536, 8192), (65536, 128)]:
            start = length - rows
            q = torch.ones((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
            pages = torch.arange(length // 64, device="cuda", dtype=torch.int32).view(1, -1)
            cache = torch.full((length // 64, 16, 136), 127, device="cuda", dtype=torch.uint8)
            keys = cache.view(-1, 136)[:, :128]
            router = RaggedMobaRouter([0, rows], [start], "cuda")
            gold = torch.arange(511, device="cuda", dtype=torch.int32)
            for exponent in (127, 121):
                cache[..., 128:] = exponent
                keys.fill_(0x11)
                keys[:511, 0] = 0x12
                ids, pos = router(q, cache, pages)
                assert torch.equal(pos, torch.arange(start, length, device="cuda"))
                full = pos >= 2044
                assert torch.equal(ids[full].sort(1).values, gold.expand_as(ids[full]))
                assert torch.equal(ids[~full], torch.where(gold < pos[~full, None] // 4, gold, -1))
                keys.fill_(0xCC)
                keys[:510] = 0x11
                keys[511] = 0x99
                ids, pos = router(q, cache, pages)
                pick = ids[pos >= 2048]
                expected = gold.clone()
                expected[-1] = 511
                assert torch.equal(pick.sort(1).values, expected.expand_as(pick))


def test_cutoff_replay_k32():
    # A single small contribution in the final scale group decides between
    # otherwise identical columns. Use a shuffled page map and padded stride.
    torch.manual_seed(492)
    for n, rows in [(4096, 4096), (16384, 512), (131072, 128), (1048576, 512)]:
        q = torch.ones((rows, 32, 256), dtype=torch.bfloat16, device="cuda")
        q[..., -1] = 2 ** -10
        pages = torch.randperm(n // 64, dtype=torch.int32, device="cuda").view(1, -1)
        physical = torch.empty((n // 64, 2184), dtype=torch.uint8, device="cuda")
        cache = physical[:, :2176].view(-1, 16, 136)
        src = torch.zeros((n // 4, 136), dtype=torch.uint8, device="cuda")
        src[:, 128:] = 127
        src[:510, :128] = 0x22
        src[510:512, :128] = 0x11
        src[511, 127] = 0x21
        cache.index_copy_(0, pages.flatten().long(), src.view(-1, 16, 136))
        plan = RaggedMobaRouter([0, rows], [n - rows], "cuda", refine_topk=True)
        ids, pos = plan(q, cache, pages)
        gold = torch.arange(511, dtype=torch.int32, device="cuda")
        gold[-1] = 511
        valid = pos >= 2048
        assert torch.equal(ids[valid].sort(1).values, gold.expand_as(ids[valid]))
        # Swap winners in place, including on a captured route.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan(q, cache, pages)
        cache[pages[0, 31].long(), 14, 127] = 0x31
        graph.replay()
        gold[-1] = 510
        assert torch.equal(ids[valid].sort(1).values, gold.expand_as(ids[valid]))


def test_fused_decode_graph_and_ties():
    # More than 128 equal boundary keys. Exercise both the single-query
    # inline pack and the shared 2..8 row pack, and the full streaming path.
    with torch.cuda.stream(torch.cuda.Stream()):
        for batch, m, n, mode in [(1, 1, 4096, True), (3, 3, 8192, True),
                                  (2, 5, 32768, "resident"), (2, 8, 16384, True),
                                  (2, 4, 32768, True), (1, 7, 65536, True)]:
            r = batch * m
            q = torch.ones((r, 32, 256), dtype=torch.bfloat16, device="cuda")
            offsets = list(range(0, r + 1, m))
            plan = RaggedMobaRouter(offsets, [n - m] * batch, "cuda", fused_decode=mode)
            assert plan.fused_queries == m and plan.resident == (n <= 8192 or mode == "resident")
            assert plan.workspace_bytes == r * (816 + plan.candidate_capacity * 8)
            pages = torch.randperm(n // 64, device="cuda", dtype=torch.int32).repeat(batch, 1)
            storage = torch.zeros((n // 64, 2192), dtype=torch.uint8, device="cuda")
            cache = storage[:, :2176].view(-1, 16, 136)
            cache[:, :, 128:] = 127
            ids, pos = plan(q, cache, pages)
            expected = torch.arange(511, device="cuda", dtype=torch.int32).expand(r, -1)
            assert torch.equal(ids.sort(1).values, expected)
            assert torch.equal(pos, torch.arange(n - m, n, device="cuda", dtype=torch.int32).repeat(batch))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan(q, cache, pages)
            # Promote a block outside the retained prefix. Remap the table
            # in place and check that graph replay uses the new address.
            cache[pages[0, 40].long(), 3, 0] = 0x22
            graph.replay()
            gold = expected.clone()
            gold[:, -1] = 643
            assert torch.equal(ids.sort(1).values, gold)
            pages[:, [40, 41]] = pages[:, [41, 40]]
            cache[:, :, 128:] = 121
            graph.replay()
            gold[:, -1] = 659
            assert torch.equal(ids.sort(1).values, gold)
            assert (plan.decode_stats[:, 2] == 1).all()
            q.neg_()
            graph.replay()
            assert torch.equal(ids.sort(1).values, expected)


def test_fused_decode_tail_and_overflow():
    # Non-power-of-two context and incomplete final tile. Place large
    # positive scores late in the history and at the current causal block.
    with torch.cuda.stream(torch.cuda.Stream()):
        for m, n in [(1, 2051), (2, 4141), (4, 16917), (6, 48967), (8, 131177)]:
            q = torch.ones((m, 32, 256), dtype=torch.bfloat16, device="cuda")
            w = (n + 63) // 64
            pages = torch.arange(w, dtype=torch.int32, device="cuda").view(1, -1)
            cache = torch.zeros((w, 16, 136), dtype=torch.uint8, device="cuda")
            cache[..., 128:] = 127
            keys = cache.view(-1, 136)
            keys[::5, 0] = 0x12
            keys[(n-m)//4-1:, 0] = 0x24
            plan = RaggedMobaRouter([0, m], [n-m], "cuda", fused_decode=True)
            ids, _ = plan(q, cache, pages)
            for i in range(m):
                end = (n - m + i) // 4
                ref = sorted(range(end), key=lambda k: 0 if k >= (n-m)//4-1 else 1 + int(k % 5 != 0))[:511]
                assert ids[i].sort().values.tolist() == sorted(ref)
            if n > 65536:
                assert (plan.decode_stats[:, 0] > plan.candidate_capacity).all()
                assert (plan.decode_stats[:, 2] == 1).all()


def test_fused_decode_dispatch():
    for m in range(1, 9):
        for b in (1, 8, 39, 78, 128, 256):
            r = b*m
            plan = RaggedMobaRouter(list(range(0, r+1, m)), [32768-m]*b,
                                    "cuda", fused_decode="resident")
            assert plan.fused_queries == m and plan.resident and plan.candidate_capacity == 0
    for offsets, starts in [([0, 1, 3], [4096, 4096]), ([0, 2, 4], [4096, 8192]),
                            ([0, 9], [4096]), ([0, 1], [1]), ([0, 1], [1048576])]:
        plan = RaggedMobaRouter(offsets, starts, "cuda", fused_decode=True)
        assert plan.fused_queries == 0 and plan.decode_stats is None
        try:
            RaggedMobaRouter(offsets, starts, "cuda", fused_decode="resident")
        except RuntimeError:
            continue
        raise AssertionError("accepted an unsupported resident shape")


def test_fused_decode_gemv_and_warp_pipeline():
    # The cutoff sample is deliberately unrepresentative. The other
    # tiles exceed the candidate budget, including multiple hits at the
    # same lane. The device must reject the list before the merge.
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, m, n in [(8, 1, 131081), (8, 1, 1048576), (64, 3, 131087), (8, 8, 524293)]:
            count = (n + 63) // 64
            q = torch.ones((b * m, 32, 256), dtype=torch.bfloat16, device="cuda")
            table = torch.arange(count, device="cuda", dtype=torch.int32).repeat(b, 1)
            cache = torch.zeros((count, 16, 136), device="cuda", dtype=torch.uint8)
            cache[..., 128:] = 127
            keys = cache.view(-1, 136)
            # GEMV estimates its cutoff per warp. A high key every fourth
            # position also tests streaming selection with many ties.
            if m == 1:
                keys[::4, 0] = 0x22
                gold = torch.arange(0, 511 * 4, 4, dtype=torch.int32, device="cuda")
            else:
                # Place the winners between sample regions. Keep every
                # sampled page empty for the candidate-overflow case.
                first = 3072
                keys[first:, 0] = 0x22
                samples = ([(2 * i + 1) * (n - m) // 1024 for i in range(8)]
                           if n <= 262144 else [(n - m) // 128])
                cache[samples, :, 0] = 0
                gold = torch.arange(first, first + 511, dtype=torch.int32, device="cuda")
            plan = RaggedMobaRouter(list(range(0, b*m+1, m)), [n-m]*b, "cuda", fused_decode=True)
            blocks, _ = plan(q, cache, table)
            assert torch.equal(blocks.sort(1).values, gold.expand_as(blocks))
            assert (plan.decode_stats[:, 2] == 1).all()
            if m > 1:
                assert (plan.decode_stats[:, 0] > plan.candidate_capacity).all()
                # A dense sample can also overestimate the cutoff. In both
                # cases the device must replay exactly the same winners.
                # Negative keys raise the norm without becoming winners.
                cache[samples, :, 0] = 0xaa
                blocks, _ = plan(q, cache, table)
                assert torch.equal(blocks.sort(1).values, gold.expand_as(blocks))
                assert (plan.decode_stats[:, 0] < 511).all()
                assert (plan.decode_stats[:, 2] == 1).all()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan(q, cache, table)
            keys[:, 0].zero_()
            # Last valid column of the final query can still be in the
            # future for the earlier queries in the same CTA.
            promoted = (n-1)//4 - 1
            keys[promoted, 0] = 0x22
            graph.replay()
            gold = torch.arange(511, dtype=torch.int32, device="cuda").expand(b*m, -1).clone()
            gold[(plan.positions//4) > promoted, -1] = promoted
            assert torch.equal(plan.blocks.sort(1).values, gold)


def test_fused_decode_last_packed_word():
    # The last four bins share a metadata word. Only causal keys from
    # that word may win, including after a graph replay with changed KV.
    with torch.cuda.stream(torch.cuda.Stream()):
        q = torch.full((8, 32, 256), 0.21875, dtype=torch.bfloat16, device="cuda")
        table = torch.arange(128, device="cuda", dtype=torch.int32)[None]
        cache = torch.zeros((128, 16, 136), device="cuda", dtype=torch.uint8)
        cache[..., 128:] = 126
        keys = cache.view(-1, 136)
        keys[:510, 0] = 0x66
        keys[510, 0] = 0x44
        keys[2045, 0] = 0x45
        keys[2046, 0] = 0x55
        plan = RaggedMobaRouter([0, 8], [8184], "cuda", fused_decode=True)
        plan(q, cache, table)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan(q, cache, table)
        expected = torch.arange(511, device="cuda", dtype=torch.int32).repeat(8, 1)
        expected[:, -1] = 2045 + torch.arange(8, device="cuda") // 4
        graph.replay()
        assert torch.equal(plan.blocks.sort(1).values, expected)
        assert (plan.decode_stats[:, 2] == 0).all()
        keys[2045:, 0].zero_()
        expected[:, -1] = 510
        graph.replay()
        assert torch.equal(plan.blocks.sort(1).values, expected)


def test_fused_decode_vector_histogram_tail():
    # Force both the second histogram pass and cutoff ties. Only the
    # final four queries can see the high key in the last packed word.
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, n, nibble in [(1, 32768, 0x36), (1, 65536, 0x37), (1, 131072, 0x47),
                             (8, 32768, 0x36), (8, 49152, 0x56), (8, 65536, 0x37),
                             (8, 98304, 0x47), (8, 131072, 0x47),
                             (64, 16384, 0x24), (64, 24576, 0x24),
                             (64, 32768, 0x36), (64, 36864, 0x36), (64, 81920, 0x37),
                             (64, 90112, 0x47), (64, 114688, 0x47), (256, 131072, 0x47)]:
            q = torch.full((b * 8, 32, 256), .25, dtype=torch.bfloat16, device="cuda")
            count = n // 64
            table = torch.arange(count - 1, -1, -1, device="cuda", dtype=torch.int32).repeat(b, 1)
            cache = torch.zeros((count, 16, 136), device="cuda", dtype=torch.uint8)
            cache[..., 128:] = 127
            logical = cache.flip(0).view(-1, 136)
            logical[:509, 0] = 0x77
            logical[509:513, 0] = nibble
            if n == 131072:
                logical[509:513, 1] = 0x01
            logical[-2:, 0] = 0x77
            cache.copy_(logical.view_as(cache).flip(0))
            plan = RaggedMobaRouter(list(range(0, b * 8 + 1, 8)), [n - 8] * b, "cuda", fused_decode=True)
            ids, _ = plan(q, cache, table)
            expected = torch.arange(511, device="cuda", dtype=torch.int32).repeat(b * 8, 1)
            expected.view(b, 8, -1)[:, 4:, -1] = n // 4 - 2
            assert torch.equal(ids.sort(1).values, expected)
            assert (plan.decode_stats[:, 2] == 0).all()


def test_fused_decode_refill_scale_replay():
    # The last lane reads the high scale word of key 15 even though its
    # query is inactive. Repair that page for every active query.
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, m, n, nibble in [(8, 3, 32768, 0x36), (64, 5, 65536, 0x37), (192, 5, 131072, 0x47)]:
            pages = n // 64
            shift = torch.arange(b, device="cuda", dtype=torch.int32) % 8
            table = (torch.arange(pages, device="cuda", dtype=torch.int32) - shift[:, None]) % pages
            q = torch.full((b * m, 32, 256), .25, dtype=torch.bfloat16, device="cuda")
            cache = torch.zeros((pages, 16, 136), dtype=torch.uint8, device="cuda")
            cache[..., 128:] = 127
            keys = cache.view(-1, 136)
            keys[:509, 0] = 0x77
            keys[509:513, 0] = nibble
            if n == 131072:
                keys[509:513, 1] = 0x01
            expected = torch.arange(511, device="cuda", dtype=torch.int32) + 16 * shift[:, None]
            expected = expected.repeat_interleave(m, dim=0)
            plan = RaggedMobaRouter(list(range(0, b * m + 1, m)), [n - m] * b, "cuda", fused_decode=True)
            plan(q, cache, table)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan(q, cache, table)
            for exponent, flag in [(127, 0), (117, 0), (103, 1), (127, 0)]:
                cache[65, 15, 135] = exponent
                graph.replay()
                assert torch.equal(plan.blocks.sort(1).values, expected)
                assert (plan.decode_stats[:, 2] == flag).all()
            # A repaired page can contribute a new winner. Multiple bad
            # pages in the same walk must still force the exact full scan.
            cache[65, 15, 0] = 0x01
            cache[65, 15, 128] = 135
            promoted = expected.clone()
            promoted[:, -1] = (65 * 16 + 15 + 16 * shift).repeat_interleave(m)
            graph.replay()
            assert torch.equal(plan.blocks.sort(1).values, promoted)
            assert (plan.decode_stats[:, 2] == 0).all()
            cache[64:72, :, 135] = 117
            graph.replay()
            assert torch.equal(plan.blocks.sort(1).values, promoted)
            assert (plan.decode_stats[:, 2] == 1).all()
            cache[64:72, :, 135] = 127
            cache[65, 15, 0] = 0
            cache[65, 15, 128] = 127
            # A single row that cannot fold makes this a mixed-scale warp.
            q[::m, :, 32:64] = 2.0 ** -38
            graph.replay()
            assert torch.equal(plan.blocks.sort(1).values, expected)
            cache[65, 15, 135] = 117
            graph.replay()
            assert torch.equal(plan.blocks.sort(1).values, expected)
            assert (plan.decode_stats[:, 2] == 0).all()


def test_fused_decode_bin_variance_replay():
    # The midpoint sees just one of two scale regimes. The four-region
    # hint must keep the tied cutoff inside the histogram for either order.
    with torch.cuda.stream(torch.cuda.Stream()):
        b, m, n = 8, 8, 32768
        pages = n // 64
        shift = torch.arange(b, device="cuda", dtype=torch.int32)
        table = (torch.arange(pages, device="cuda", dtype=torch.int32) - shift[:, None]) % pages
        q = torch.full((b * m, 32, 256), .25, dtype=torch.bfloat16, device="cuda")
        cache = torch.full((pages, 16, 136), 0x99, device="cuda", dtype=torch.uint8)
        cache[..., 128:] = 127
        cache[:pages // 2, :, 128:] = 128
        keys = cache.view(-1, 136)
        keys[:513, :128] = 0
        keys[:509, :2] = 0x77
        keys[509:513, 0] = 0x67
        expected = torch.arange(511, device="cuda", dtype=torch.int32) + 16 * shift[:, None]
        expected = expected.repeat_interleave(m, dim=0)
        plan = RaggedMobaRouter(list(range(0, b * m + 1, m)), [n - m] * b, "cuda", fused_decode=True)
        plan(q, cache, table)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan(q, cache, table)
        for first, second in [(128, 127), (127, 128), (0, 0)]:
            if first:
                cache[33:pages // 2, :, 128:] = first
                cache[pages // 2:, :, 128:] = second
            else:
                cache[33::2, :, 128:] = 127
                cache[34::2, :, 128:] = 128
            graph.replay()
            assert torch.equal(plan.blocks.sort(1).values, expected)
            assert (plan.decode_stats[:, 2] == 0).all()


def test_fused_decode_sampled_cutoff_replay():
    # At 96 rows recovery runs in the merge CTA. Larger batches
    # run the same selector from the deferred repair grid.
    for b in (12, 13, 128):
        _sampled_cutoff_replay(b)


def _sampled_cutoff_replay(b):
    # The central sample is never a winner. Making it more negative
    # raises the estimated cutoff above the largest positive score.
    with torch.cuda.stream(torch.cuda.Stream()):
        m, n = 8, 524288
        pages = n // 64
        q = torch.full((b * m, 32, 256), .25, dtype=torch.bfloat16, device="cuda")
        table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device="cuda").repeat(b, 1)
        logical = torch.zeros((n // 4, 136), device="cuda", dtype=torch.uint8)
        logical[:, 128:] = 127
        logical[:510, 0] = 0x77
        logical[510, 0] = 0x34
        logical[-2:, 0] = 0x44
        cache = logical.view(pages, 16, 136).flip(0)
        sample = cache[pages - 1 - (n - m) // 128]
        sample[:, 0] = 0x99
        plan = RaggedMobaRouter(list(range(0, b * m + 1, m)), [n - m] * b, "cuda", fused_decode=True)
        expected = torch.arange(511, device="cuda", dtype=torch.int32).repeat(b * m, 1)
        expected.view(b, m, -1)[:, 4:, -1] = n // 4 - 2
        plan(q, cache, table)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan(q, cache, table)
        # Exercise a saturated bin, a full replay, then a clean merge.
        for fill, first, status in [(0, 0x99, 2), (0xff, 0xff, 1), (0, 0xaa, 0), (0, 0x99, 2)]:
            sample[:, :128].fill_(fill)
            sample[:, 0] = first
            graph.replay()
            assert torch.equal(plan.blocks.sort(1).values, expected)
            assert (plan.decode_stats[:, 2] == status).all()


def test_fused_decode_stratified_cutoff():
    # A high-energy page at the midpoint would force a full replay with
    # single-page sampling. The positive scores all land in the top bin.
    # Rotate the mapping to exercise request indexing during K32 repair.
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, n in [(2, 163840), (16, 196608), (16, 262144)]:
            m, pages = 8, n // 64
            cache = torch.zeros((pages, 16, 136), device="cuda", dtype=torch.uint8)
            cache[..., 128:] = 127
            keys = cache.view(-1, 136)
            keys[:511, 0] = 0x77
            keys[511, 0] = 0x44
            shift = torch.arange(b, device="cuda", dtype=torch.int32)
            cache[(n - m) // 128 - shift.long(), :, :128] = 0xff
            table = (torch.arange(pages, device="cuda", dtype=torch.int32) - shift[:, None]) % pages
            q = torch.full((b * m, 32, 256), .25, dtype=torch.bfloat16, device="cuda")
            plan = RaggedMobaRouter(list(range(0, b * m + 1, m)), [n - m] * b, "cuda", fused_decode=True)
            ids, _ = plan(q, cache, table)
            expected = torch.arange(511, device="cuda", dtype=torch.int32) + 16 * shift[:, None]
            assert torch.equal(ids.sort(1).values, expected.repeat_interleave(m, dim=0))
            assert (plan.decode_stats[:, 0] == 512).all()
            assert (plan.decode_stats[:, 2] == 2).all()


def test_fused_decode_paired_page_walks():
    # A partial final page follows several paired CTAs. Only the last
    # query sees the high key. The next, still masked key is even larger.
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, m, n in [(64, 1, 28677), (32, 2, 132101), (128, 2, 196677), (257, 1, 262085)]:
            pages = (n + 63) // 64
            cache = torch.zeros((pages, 16, 136), dtype=torch.uint8, device="cuda")
            cache[..., 128:] = 127
            table = torch.randperm(pages, dtype=torch.int32, device="cuda")
            q = torch.full((b * m, 32, 256), .25, dtype=torch.bfloat16, device="cuda")
            if m == 2:
                q[1::2] *= 2
            last = (n - 1) // 4 - 1
            winners = torch.arange(511, dtype=torch.int32, device="cuda") * (last // 512)
            cache[table[winners.long() // 16].long(), winners.long() % 16, 0] = 0x44
            for k, score in [(last, 0x56), (last + 1, 0x77)]:
                cache[table[k // 16].long(), k % 16, 0] = score
            plan = RaggedMobaRouter(list(range(0, b * m + 1, m)), [n - m] * b, "cuda", fused_decode=True)
            ids, pos = plan(q, cache, table.repeat(b, 1))
            expected = winners.repeat(b * m, 1)
            expected[pos // 4 > last, -1] = last
            assert torch.equal(ids.sort(1).values, expected)
            assert torch.equal(plan.decode_stats[:, 0], 511 + (pos // 4 > last).int())


def test_fused_decode_exceptional_pages():
    # A previously absent winner has 32 coefficients of 6 * 2^-13.
    # The individual products round to zero in the E4M3 projection, but
    # their K32 sum beats the 511th key (one coefficient of 0.5 * 2^-5).
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, qlen, n in [(8, 3, 147456), (24, 3, 147456), (32, 5, 196621), (256, 8, 262144)]:
            pages = (n + 63) // 64
            table = torch.arange(pages - 1, -1, -1, device="cuda", dtype=torch.int32)
            cache = torch.zeros((pages, 16, 136), device="cuda", dtype=torch.uint8)
            cache[..., 128:] = 122
            cache[table[:32].long(), :, 0] = 0x44
            cache[table[31].long(), 14, 0] = 1
            cache[table[31].long(), 15, 0] = 0
            rows = b * qlen
            q = torch.full((rows, 32, 256), .5, dtype=torch.bfloat16, device="cuda")
            plan = RaggedMobaRouter(list(range(0, rows + 1, qlen)), [n - qlen] * b, "cuda", fused_decode=True)
            mapping = table.repeat(b, 1)
            plan(q, cache, mapping)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan(q, cache, mapping)
            target = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
            last = (n - 1) // 4 - 1
            # Switch between one exact page ID, colliding reports from
            # different CTAs and a clean scan without recapturing the graph.
            for enabled, extra in [(True, False), (True, True), (False, False), (False, True), (True, False)]:
                cache[table[71].long(), 15, 135] = 117 if extra else 122
                cache[table[last // 16].long(), last % 16, 112:128] = 0x77 if enabled else 0
                cache[table[last // 16].long(), last % 16, 135] = 114 if enabled else 122
                graph.replay()
                expected = target.clone()
                if enabled:
                    expected[plan.positions // 4 > last, -1] = last
                assert torch.equal(plan.blocks.sort(1).values, expected)
                assert (plan.decode_stats[:, 2] == 0).all()


def test_fused_decode_repaired_bins_and_page_limit():
    # A spread of winners exercises every nibble position. Large and
    # small exponents on otherwise zero groups must not change the set.
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, m, n in [(1, 1, 16384), (8, 1, 16384), (8, 5, 262144), (64, 8, 262144)]:
            pages = n // 64
            cache = torch.zeros((pages, 16, 136), dtype=torch.uint8, device="cuda")
            table = torch.arange(pages, dtype=torch.int32, device="cuda").repeat(b, 1)
            q = torch.full((b * m, 32, 256), .5, dtype=torch.bfloat16, device="cuda")
            i = torch.arange(511, device="cuda")
            gold = i * 7 + 2 if m == 1 else i * 128 + (i * 7) % 16
            cache.view(-1, 136)[gold, 0] = 0x66
            cache[..., 128:] = 124
            plan = RaggedMobaRouter(list(range(0, b * m + 1, m)), [n - m] * b, "cuda", fused_decode=True)
            plan(q, cache, table)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan(q, cache, table)
            for count in (1, 16, 32, 33, 0):
                cache[..., 128:] = 124
                step = 5 if m == 1 else 120
                cache[:count * step:step, 15, 135] = 117
                cache[:count * step:2 * step, 0, 129] = 137
                for _ in range(3):
                    graph.replay()
                    assert torch.equal(plan.blocks.sort(1).values, gold.int().expand_as(plan.blocks))


def test_fused_decode_queued_tail():
    # Exercise both halves of the masks and the unpaired producer.
    # Use the same causal tail on either side of both scheduling cutoffs.
    cases = [
        (8, 3, 131077),
        (26, 5, 196621),
        (27, 5, 196621),
        (31, 5, 196621),
        (32, 5, 196621),
        (256, 8, 262029),
    ]
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, m, n in cases:
            pages = (n + 63) // 64
            table = torch.arange(pages - 1, -1, -1, device="cuda", dtype=torch.int32)
            cache = torch.zeros((pages, 16, 136), device="cuda", dtype=torch.uint8)
            cache[..., 128:] = 127
            # Make the final winner unique at the cutoff.
            cache[table[:32].long(), :, 0] = 0x44
            cache[table[31].long(), -1, 0] = 0
            cache[table[31].long(), -2, 0] = 0x42
            last = (n - 1) // 4 - 1
            for k, value in [(last, 0x56), (last + 1, 0x77)]:
                cache[table[k // 16].long(), k % 16, 0] = value
            q = torch.full((b * m, 32, 256), .25, dtype=torch.bfloat16, device="cuda")
            plan = RaggedMobaRouter(list(range(0, b * m + 1, m)), [n - m] * b, "cuda", fused_decode=True)
            ids, pos = plan(q, cache, table.repeat(b, 1))
            expected = torch.arange(511, dtype=torch.int32, device="cuda").repeat(b * m, 1)
            expected[pos // 4 > last, -1] = last
            assert torch.equal(ids.sort(1).values, expected)
            assert torch.equal(plan.decode_stats[:, 0], 511 + (pos // 4 > last).int())


def test_fused_decode_page_permutation():
    # Use different logical winners in each run of 32 per producer. The
    # high key at the end is visible only to the last four queries.
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, n in [(1, 262144), (2, 163840), (8, 196608), (8, 262144),
                     (15, 262144), (256, 196608), (39, 524288), (128, 1048576)]:
            count = n // 64
            table = (torch.arange(count, device="cuda", dtype=torch.int32) * 3911 + 37) % count
            cache = torch.zeros((count, 16, 136), device="cuda", dtype=torch.uint8)
            cache[..., 128:] = 127
            winners = torch.arange(511, device="cuda", dtype=torch.int32) * 31
            cache[table[winners.long() // 16].long(), winners.long() % 16, 0] = 0x56
            cache[table[-1].long(), -2, 0] = 0x77
            cache[table[(n - 8) // 128].long(), :, 0] = 0x99
            q = torch.full((b * 8, 32, 256), .25, dtype=torch.bfloat16, device="cuda")
            plan = RaggedMobaRouter(list(range(0, b * 8 + 1, 8)), [n - 8] * b, "cuda", fused_decode=True)
            ids, _ = plan(q, cache, table.repeat(b, 1))
            expected = winners.repeat(b * 8, 1)
            expected.view(b, 8, -1)[:, 4:, -1] = n // 4 - 2
            assert torch.equal(ids.sort(1).values, expected)


def test_fused_decode_sorted_tail_and_mixed_scales():
    # One partial page after many full sort groups. Give the last visible
    # key a higher score than every interior key and poison the padding.
    with torch.cuda.stream(torch.cuda.Stream()):
        _check_sorted_tail(128, 131072, 13)
        _check_sorted_tail(256, 262128, 64)


def test_fused_decode_candidate_merge_boundary():
    # The first sampled page is beyond every nonzero key. The cutoff
    # estimate stays zero while the number of hits crosses 5 * 256.
    with torch.cuda.stream(torch.cuda.Stream()):
        b, m, n = 32, 5, 262144
        rows, pages = b * m, n // 64
        q = torch.full((rows, 32, 256), .25, dtype=torch.bfloat16, device="cuda")
        cache = torch.zeros((pages, 16, 136), device="cuda", dtype=torch.uint8)
        cache[..., 128:] = 122
        keys = cache.view(-1, 136)
        table = torch.arange(pages, dtype=torch.int32, device="cuda").repeat(b, 1)
        plan = RaggedMobaRouter(list(range(0, rows + 1, m)), [n - m] * b, "cuda", fused_decode=True)
        keys[:510, 0] = 0x77
        keys[510, 0] = 0x33
        expected = torch.arange(511, dtype=torch.int32, device="cuda").repeat(rows, 1)
        plan(q, cache, table)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan(q, cache, table)
        # A dirty page has no hits but reserves 16 slots for exact scores.
        for count, dirty in [(1280, False), (1281, False), (1264, True), (1265, True), (1279, False)]:
            keys[511:count, 0] = 0x11
            keys[count:1281, 0] = 0
            cache[128, 0, 128] = 117 if dirty else 122
            graph.replay()
            assert torch.equal(plan.blocks, expected)
            assert (plan.decode_stats[:, 0] == count).all()
            assert (plan.decode_stats[:, 2] == 0).all()


def test_fused_decode_bitmap_boundary():
    # Key 65535 is bit 31 of the final word. Key 65536 must never alias bit 0.
    with torch.cuda.stream(torch.cuda.Stream()):
        b, m = 128, 8
        q = torch.full((b * m, 32, 256), 0.25, dtype=torch.bfloat16, device="cuda")
        winners = torch.arange(511, device="cuda", dtype=torch.int32) * 127
        for last in (65535, 65536):
            n = 4 * (last + 1) + 1
            pages = (n + 63) // 64
            table = torch.arange(pages, device="cuda", dtype=torch.int32).flip(0).repeat(b, 1)
            logical = torch.zeros((pages, 16, 136), device="cuda", dtype=torch.uint8)
            logical[..., 128:] = 124
            keys = logical.view(-1, 136)
            keys[winners.long(), 0] = 0x44
            for idx, score in zip(winners[-5:], (0x43, 0x42, 0x41, 0x40, 0x03)):
                keys[idx.long(), 0] = score
            keys[last - 3, 0] = 0x77
            keys[last, 0] = 0x77
            plan = RaggedMobaRouter(list(range(0, b * m + 1, m)), [n - m] * b, "cuda", fused_decode=True)
            ids, pos = plan(q, logical.flip(0), table)
            expected = winners.repeat(b * m, 1)
            expected[:, -1] = last - 3
            expected[pos // 4 > last, -2:] = torch.tensor([last - 3, last], device="cuda", dtype=torch.int32)
            assert torch.equal(ids.sort(1).values, expected)
            assert (plan.decode_stats[:, 2] == 0).all()
            if last == 65535:
                assert torch.equal(ids, expected)


def test_fused_decode_request_partition():
    # Sparse storage touches only the mapped pages, but the allocator
    # must still reserve the full address range of the large-pool kernel.
    capacity = 15 << 19
    if torch.cuda.mem_get_info()[0] < capacity * 16 * 136 + (2 << 30):
        from unittest import SkipTest
        raise SkipTest("insufficient memory for a full physical address range")
    with torch.cuda.stream(torch.cuda.Stream()):
        _check_sorted_tail(256, 262128, 13, capacity)


def _check_sorted_tail(b, tail, extra, capacity=None):
    n = 4 * tail + extra
    count = (n + 63) // 64
    table = (torch.arange(count, device="cuda", dtype=torch.int32) * 59 + 37) % count
    if capacity is not None:
        # Interleave far physical bands, keeping logical winners unchanged.
        table = table * (capacity // count)
    pages = table.repeat(b, 1)
    cache = torch.empty((capacity or count, 16, 136), device="cuda", dtype=torch.uint8)
    cache[table.long(), :, :128] = 0
    cache[table.long(), :, 128:] = 124
    winners = torch.arange(511, device="cuda", dtype=torch.int32) * 127
    cache[table[winners.long() // 16].long(), winners.long() % 16, 0] = 0x44
    # Separate the boundary scores to exercise selection without a rescan.
    for idx, score in zip(winners[-5:], (0x43, 0x42, 0x41, 0x40, 0x03)):
        cache[table[idx.long() // 16].long(), idx.long() % 16, 0] = score
    cache[table[-1].long(), :3, 0] = 0x77
    # Poison all keys past the visible end of the final page.
    invisible = (extra - 1) // 4
    cache[table[-1].long(), invisible:, 0] = 0x77
    # One group cannot be folded losslessly. Without its own exponent
    # the decoy would outrank all interior winners in that row.
    cache[table[1].long(), 0, 16] = 0x77
    for m in (1, 5, 8):
        q = torch.full((b * m, 32, 256), 0.25, dtype=torch.bfloat16, device="cuda")
        q[::2, :, 32:64] = 2.0 ** -38
        plan = RaggedMobaRouter(list(range(0, b * m + 1, m)), [n - m] * b, "cuda", fused_decode=True)
        ids, pos = plan(q, cache, pages)
        expected = winners.repeat(b * m, 1)
        expected[1::2, -1] = 16
        expected[1::2] = expected[1::2].sort(1).values
        for i in range(3):
            visible = pos // 4 > tail + i
            expected[visible, 510 - i] = tail + i
        assert torch.equal(ids.sort(1).values, expected.sort(1).values)
        assert (plan.decode_stats[:, 2] == 0).all()


def test_fused_decode_short_q1_tail_and_ties():
    # Exercise both sides of the borrowed final word, including an odd
    # candidate stride. The last eligible key is the only large one.
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, n in [(1, 8192), (8, 8193), (1, 16384), (8, 16384),
                     (1, 16385), (8, 32761), (8, 65536),
                     (1, 32773), (1, 49153), (1, 49157), (1, 57345),
                     (1, 57349), (1, 65533)]:
            pages = (n + 63) // 64
            q = torch.full((b, 32, 256), .25, device="cuda", dtype=torch.bfloat16)
            table = torch.arange(pages - 1, -1, -1, device="cuda", dtype=torch.int32).repeat(b, 1)
            cache = torch.zeros((pages, 16, 136), device="cuda", dtype=torch.uint8)
            cache[..., 128:] = 127
            plan = RaggedMobaRouter(list(range(b + 1)), [n - 1] * b, "cuda", fused_decode=True)
            gold = torch.arange(511, dtype=torch.int32, device="cuda")
            end = (n - 1) // 4
            cache[pages - 1 - end // 16, end % 16, 0] = 0x77
            for byte in (0x66, 0, 0x55):
                last = end - 1
                cache[pages - 1 - last // 16, last % 16, 0] = byte
                gold[-1] = last if byte else 510
                blocks, pos = plan(q, cache, table)
                assert (pos == n - 1).all()
                assert torch.equal(blocks.sort(1).values, gold.expand_as(blocks))


def test_refined_append_layout_and_scale_replay():
    # Check both the four-lane and single-warp boundary resolvers.
    # A captured graph must also handle a new exponent outside that range.
    torch.manual_seed(991)
    with torch.cuda.stream(torch.cuda.Stream()):
        n = 131072
        pages = torch.randperm(n // 64, device="cuda", dtype=torch.int32)[None]
        pool = torch.empty((pages.numel(), 11776), device="cuda", dtype=torch.uint8)
        cache = pool[:, 9216:11392].view(-1, 16, 136)
        cache[..., :128].random_(0, 256)
        cache[..., 128:].random_(123, 126)
        for rows in (80, 112, 128, 192, 256, 320, 384, 448, 496, 2048):
            q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
            plan = RaggedMobaRouter([0, rows], [n - rows], "cuda", refine_topk=True)
            split = RaggedMobaRouter([0, rows], [n - rows], "cuda", tile=64, refine_topk=True)
            plan(q, cache, pages)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan(q, cache, pages)
            for exponent in (124, 138, 125):
                cache[pages[0, 11].long(), 3, 129] = exponent
                graph.replay()
                ref, pos = split(q, cache, pages)
                assert torch.equal(plan.positions, pos)
                assert torch.equal(plan.blocks.sort(1).values, ref.sort(1).values)


def test_fused_decode_pooled_short_replay():
    # The final candidate changes across the 4K boundary and between
    # queries. Invalid exponents must take the same exact replay on graph.
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, m, n in [(1, 1, 2049), (8, 1, 4096), (1, 8, 4101), (8, 4, 16384), (1, 8, 32768)]:
            count = (n + 63) // 64
            pages = torch.arange(count, device="cuda", dtype=torch.int32)[None].expand(b, -1).contiguous()
            cache = torch.zeros((count, 16, 136), dtype=torch.uint8, device="cuda")
            cache[..., 128:] = 124
            keys = cache.view(-1, 136)
            keys[:511, 0] = 0x44
            q = torch.full((b * m, 32, 256), 0.25, dtype=torch.bfloat16, device="cuda")
            plan = RaggedMobaRouter(list(range(0, b * m + 1, m)), [n - m] * b, "cuda", fused_decode=True)
            plan(q, cache, pages)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan(q, cache, pages)
            target = torch.arange(511, device="cuda", dtype=torch.int32).repeat(b * m, 1)
            last = (n - 1) // 4 - 1
            for exponent in (124, 138, 124):
                keys[last, 0] = 0x77
                keys[last, 128] = exponent
                graph.replay()
                expected = target.clone()
                expected[plan.positions // 4 > last, -1] = last
                assert torch.equal(plan.blocks.sort(1).values, expected.sort(1).values)


def test_fused_decode_resident_bulk_replay():
    # Cover each resident CTA size with a partial page and with a scale
    # outside the folded E4M3 range in a non-leading warp.
    with torch.cuda.stream(torch.cuda.Stream()):
        for b, m, n in [(32, 2, 12101), (39, 4, 16381), (39, 3, 16371), (52, 3, 12293),
                        (64, 4, 16379), (78, 2, 10527), (96, 1, 15311), (128, 1, 16361),
                        (192, 1, 16187), (224, 1, 16379), (256, 1, 16377)]:
            count = (n + 63) // 64
            table = torch.arange(count - 1, -1, -1, dtype=torch.int32, device="cuda").repeat(b, 1)
            cache = torch.zeros((count, 16, 136), dtype=torch.uint8, device="cuda")
            cache[..., 128:] = 124
            cache[-32:, :, 0] = 0x77
            cache[-32, -1, 0] = 0
            cache[-32, -2, 0] = 0x44
            q = torch.full((b * m, 32, 256), 0.25, dtype=torch.bfloat16, device="cuda")
            plan = RaggedMobaRouter(list(range(0, b*m+1, m)), [n-m] * b, "cuda", fused_decode=True)
            assert plan.resident and plan.candidate_capacity == 0
            gold = torch.arange(511, device="cuda", dtype=torch.int32).expand(b*m, -1)
            plan(q, cache, table)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan(q, cache, table)
            for exponent in (124, 138, 103, 124):
                cache[-6, 13, 135] = exponent
                graph.replay()
                assert torch.equal(plan.blocks.sort(1).values, gold)
                replay = exponent == 103 or (exponent == 138 and m == 1)
                assert (plan.decode_stats[:, 2] == int(replay)).all()
            if m > 1:
                # More than one invalid page per warp requires a full replay.
                cache[:65, 13, 135] = 138
                graph.replay()
                assert torch.equal(plan.blocks.sort(1).values, gold)
                assert (plan.decode_stats[:, 2] == 1).all()


def test_refined_cutoff_tie_order():
    # Both the direct and radix resolvers must break ties by logical ID.
    with torch.cuda.stream(torch.cuda.Stream()):
        for n, rows in ((4096, 96), (8192, 156), (16384, 512)):
            pages = torch.arange(n // 64, device="cuda", dtype=torch.int32)[None]
            cache = torch.zeros((n // 64, 16, 136), device="cuda", dtype=torch.uint8)
            cache[..., 128:] = 124
            keys = cache.view(-1, 136)
            keys[:510, 0] = 0x77
            q = torch.full((rows, 32, 256), 0.25, dtype=torch.bfloat16, device="cuda")
            plan = RaggedMobaRouter([0, rows], [n - rows], "cuda", refine_topk=True)
            plan(q, cache, pages)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan(q, cache, pages)
            expected = torch.arange(511, device="cuda", dtype=torch.int32).expand(rows, -1)
            for count in (2, 128, 129, 256, 507):
                keys[510:510 + count, 0] = 0x44
                for _ in range(3):
                    graph.replay()
                    assert torch.equal(plan.blocks.sort(1).values, expected)
