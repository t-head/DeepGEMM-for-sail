from statistics import median

import pytest
import torch

import deep_gemm
from deep_gemm.q_b import q_b_packet_permutation
from deep_gemm.testing import bench


def fp8_operand(shape, generator, row_scales=None):
    values = torch.randn(shape, generator=generator).clamp(-4, 4).to(torch.float8_e4m3fn)
    scales = torch.rand((shape[0], 1), generator=generator) * 0.08 + 0.02
    if row_scales is not None:
        scales[:len(row_scales), 0] = torch.tensor(row_scales)
    return values, scales


def normalize(values, weight, eps, multiplier=1, *, keep_fp32=False):
    values = values.float()
    inverse = (values.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    normalized = (values * inverse) * (weight.float() * multiplier)
    return normalized if keep_fp32 else normalized.bfloat16()


def gemm_reference(a, b):
    return ((a[0].float() @ b[0].float().T) * a[1] * b[1].T).bfloat16()


def cache_reference(kv, weight, cos_sin, positions, eps, *, keep_fp32=False, uniform_fp8=False):
    kv = normalize(kv, weight, eps, keep_fp32=keep_fp32 or uniform_fp8).float()
    cos, sin = cos_sin[positions.long()].chunk(2, dim=-1)
    even, odd = kv[:, 448::2].clone(), kv[:, 449::2].clone()
    if keep_fp32 or uniform_fp8:
        kv[:, 448::2] = torch.addcmul(even * cos, odd, sin, value=-1)
        kv[:, 449::2] = torch.addcmul(odd * cos, even, sin)
    else:
        kv[:, 448::2] = (even * cos - odd * sin).bfloat16().float()
        kv[:, 449::2] = (even * sin + odd * cos).bfloat16().float()
    if uniform_fp8:
        return kv.bfloat16().to(torch.float8_e4m3fn).view(torch.uint8), None
    groups = kv.view(-1, 16, 32)
    mantissa, exponent = torch.frexp(groups.abs().amax(dim=-1))
    # 448 = 0.875 * 2**9. Compare mantissas to handle exact FP32 scale boundaries.
    exp = (exponent - 9 + (mantissa > 0.875)).clamp_min(-13)
    exp = torch.where(mantissa == 0, -13, exp)
    payload = (groups * (-exp).exp2().unsqueeze(-1)).to(torch.float8_e4m3fn)
    return payload.view(torch.uint8).flatten(1), (exp + 127).to(torch.uint8)


def require_m890():
    if not torch.cuda.is_available() or not torch.cuda.get_device_name().startswith("ZW-M890"):
        pytest.skip("requires PPU1.5")


@pytest.mark.parametrize("n", [32768, 36864])
@pytest.mark.parametrize("m", [7, 32, 33, 64, 129, 192, 224, 256])
def test_v41f_qkv_lora(n, m):
    require_m890()
    run_case(m, n, check_replay=m in (32, 129, 192, 224, 256))


def test_v41f_qkv_lora_general(monkeypatch):
    require_m890()
    monkeypatch.setenv("DG_V41F_QKV_LORA_GENERAL", "1")
    run_case(192, 32768, check_replay=True)
    run_case(320, 36864, check_replay=True)


def test_v41f_qkv_lora_prefill_tail():
    require_m890()
    run_case(513, 32768, check_replay=True)


@pytest.mark.parametrize("m,skip_slot_zero", [(32, False), (129, True)])
def test_v41f_qkv_lora_uniform_fp8(m, skip_slot_zero):
    require_m890()
    run_case(m, 32768, slots_per_page=17, cache_slot_bytes=512,
             skip_slot_zero=skip_slot_zero, check_replay=True)


@pytest.mark.parametrize("n", [32768, 36864])
@pytest.mark.parametrize("m", [192, 256])
def test_v41f_qkv_lora_packet_q_b(n, m):
    require_m890()
    run_packet_case(m, n)


@pytest.mark.parametrize("general", [False, True])
def test_v41f_qkv_lora_projected_split(general, monkeypatch):
    require_m890()
    monkeypatch.setenv("DG_V41F_QKV_LORA_GENERAL", str(int(general)))
    replay_v41f_qkv_lora({
        "data_type": torch.float8_e4m3fn, "projected_split": 1, "cache_slot_bytes": 512,
        "m": 256, "n": 36864, "cos_rows": 53, "cache_pages": 17, "slots_per_page": 17,
        "page_stride_bytes": 9216, "eps": 1e-4, "skip_slot_zero": int(general),
    }, check_accuracy=True)


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("n,skip_slot_zero", [(32768, False), (36864, True)])
def test_v41f_qkv_lora_packet_q_b_replay(m, n, skip_slot_zero):
    require_m890()
    replay_v41f_qkv_lora({
        "data_type": torch.float8_e4m3fn, "packet_q_b": 1, "cache_slot_bytes": 512,
        "m": m, "n": n, "cos_rows": 19, "cache_pages": 2, "slots_per_page": 3,
        "page_stride_bytes": 2048, "eps": 1e-4, "skip_slot_zero": int(skip_slot_zero),
    }, check_accuracy=True)


def test_v41f_qkv_lora_packet_q_b_replay_dummy_only():
    require_m890()
    replay_v41f_qkv_lora({
        "data_type": torch.float8_e4m3fn, "packet_q_b": 1, "cache_slot_bytes": 512,
        "m": 1, "n": 32768, "cache_pages": 1, "slots_per_page": 1, "skip_slot_zero": 1,
    }, check_accuracy=True)


@pytest.mark.parametrize("n", [32768, 36864])
def test_v41f_qkv_lora_packet_q_b_general(n, monkeypatch, capfd):
    require_m890()
    monkeypatch.setenv("DG_V41F_QKV_LORA_GENERAL", "1")
    monkeypatch.setenv("show_log", "1")
    run_packet_case(128, n, check_accuracy=False)
    out = capfd.readouterr().out
    assert (f"[Q_B GEMM] M:128, N:{n}, mode=general, split_index:{int(n == 36864)}, "
            "split_index_fallback:") in out
    assert "packet_store:0, prefetch_next:0, dense_s2:0" in out
    assert "[V41fQkvLora] B ThreadblockShape" not in out
    run_packet_case(128, n)


@pytest.mark.parametrize("m,n", [(256, 32768), (256, 36864), (2048, 36864)])
def test_projected_q8_shared_replay(m, n):
    require_m890()
    replay_v41f_qkv_lora({
        "data_type": torch.float8_e4m3fn, "m": m, "n": n,
        "native_q8": 1, "projected_split": int(n == 36864), "cache_slot_bytes": 512,
        "skip_slot_zero": 1,
    }, check_accuracy=True)


@torch.inference_mode()
def run_packet_case(m, n, *, cos_rows=512, cache_pages=None, slots_per_page=16,
                    page_stride_bytes=None, eps=1e-6, skip_slot_zero=True,
                    check_accuracy=True, benchmark=False, projected_split=False, native_q8=False,
                    projected_q8=False):
    assert n in (32768, 36864)
    if projected_split and (native_q8 or m != 256 or n != 36864):
        raise ValueError("Projected split requires BF16 Q at M=256, N=36864")
    main = 32768
    generator = torch.Generator().manual_seed(1873)
    x, wa, wb = [
        tuple(t.cuda() for t in fp8_operand(shape, generator))
        for shape in ((m, 5120), (1792, 5120), (n, 1280))
    ]
    packet = deep_gemm.prepare_q_b_packet_weights(wb[0][:main], wb[1][:main])
    if n != main:
        packet = (
            torch.cat((packet[0].view(torch.uint8), wb[0][main:].view(torch.uint8))).view(wb[0].dtype),
            torch.cat((packet[1], wb[1][main:])),
        )
    undo = q_b_packet_permutation(x[0].device).argsort()
    q_norm = (torch.rand(1280, generator=generator) + 0.5).bfloat16().cuda()
    kv_norm = (torch.rand(512, generator=generator) + 0.5).bfloat16().cuda()
    angles = torch.rand(cos_rows, 32, generator=generator) * 8 - 4
    rope = torch.cat((angles.cos(), angles.sin()), dim=-1).cuda()
    positions = torch.arange(m, device="cuda", dtype=torch.int32).mul_(17).remainder_(len(rope))
    page_size = slots_per_page
    pages = (m + page_size - 1) // page_size + 1 if cache_pages is None else cache_pages
    capacity = pages * page_size
    stride = page_size * 512 if page_stride_bytes is None else page_stride_bytes
    first_slot = int(skip_slot_zero)
    slots = torch.full((m,), -1, device="cuda", dtype=torch.int32)
    # Keep at least one valid write at tiny M, but still exercise ignored slots.
    # Spread writes across pages so replay checks the recorded stride.
    sentinels = [0, -1, capacity] if skip_slot_zero else [-1, capacity]
    if capacity == first_slot:
        # A one-slot cache that reserves slot zero can legitimately only skip writes.
        slots[0] = 0
        reserved = 1
        sentinels = [-1, capacity]
    elif not skip_slot_zero and m > 1 and capacity > 1:
        slots[0:2] = slots.new_tensor([0, capacity - 1])
        reserved = 2
    else:
        slots[0] = first_slot if m == 1 else capacity - 1
        reserved = 1
    n_sentinels = min(m - reserved, len(sentinels))
    slots[reserved:reserved + n_sentinels] = slots.new_tensor(sentinels[:n_sentinels])
    start = reserved + n_sentinels
    count = min(m - start, max(capacity - 2, 0))
    slots[start:start + count] = torch.arange(1, 1 + count, device="cuda", dtype=torch.int32)

    def cache_buffers():
        backing = torch.empty((pages, stride), device="cuda", dtype=torch.uint8)
        view = backing.as_strided((pages, page_size, 1, 512), (stride, 512, 512, 1))
        return backing, view.view(torch.float8_e4m3fn)

    ref_bytes, cache_ref = cache_buffers()
    plain_bytes, cache_plain = cache_buffers()
    out_bytes, cache_out = cache_buffers()

    def output(columns):
        backing = torch.full((m * columns + 128,), 1024, device="cuda", dtype=torch.bfloat16)
        return backing[:m * columns].view(m, columns), backing[m * columns:]

    q_ref, _ = output(n)
    q_plain, _ = output(n)
    q_out, guard_q = output(main)
    if native_q8:
        def shared_views():
            storage = torch.full((m * (main + 2 * (n - main)) + 128,), 0xA5, device="cuda", dtype=torch.uint8)
            query = storage[:m * main].view(torch.float8_e4m3fn).view(m, main)
            index = storage[m * main:-128].view(torch.bfloat16).view(m, 4096) if n != main else None
            return storage, query, index

        q8_bytes, q8, index_out = shared_views()
        other_bytes, other_q8, other_index = shared_views()
        other_kv_bytes, other_kv = cache_buffers()
        guard_index = None
    else:
        index_out, guard_index = output(n - main) if n != main else (None, None)
    regular = deep_gemm.experimental.v41f_qkv_lora_uniform_fp8
    direct = deep_gemm.experimental.v41f_qkv_lora_uniform_fp8_packet_q_b

    def reorder_baseline():
        if projected_split:
            regular(x, wa, wb, q_norm, kv_norm, positions, rope, slots, q_ref, cache_ref,
                    eps, skip_slot_zero=skip_slot_zero)
            return q_ref[:, :main], q_ref[:, main:].contiguous()
        regular(x, wa, packet, q_norm, kv_norm, positions, rope, slots, q_ref, cache_ref,
                eps, skip_slot_zero=skip_slot_zero)
        return q_ref[:, :main].index_select(1, undo), q_ref[:, main:].contiguous()

    def projected_baseline():
        # wb is already in projected order; splitting its output needs only views.
        regular(x, wa, wb, q_norm, kv_norm, positions, rope, slots, q_plain, cache_plain,
                eps, skip_slot_zero=skip_slot_zero)
        return q_plain[:, :main], q_plain[:, main:]

    def project(use_projected, out, kv, index):
        api, weights = (regular, wb) if use_projected else (direct, packet)
        api(x, wa, weights, q_norm, kv_norm, positions, rope, slots, out, kv,
            eps, skip_slot_zero=skip_slot_zero, index_q=index)

    def candidate():
        project(projected_split or projected_q8, q8 if native_q8 else q_out, cache_out, index_out)

    def other_layout():
        project(not projected_q8, other_q8, other_kv, other_index)

    if not check_accuracy and not benchmark:
        candidate()
        torch.cuda.synchronize()
        return

    def reset():
        for backing in (ref_bytes, plain_bytes, out_bytes):
            backing.fill_(0xA5)
        q_out.fill_(float("nan"))
        if native_q8:
            q8_bytes.fill_(0xA5)
            other_bytes.fill_(0xA5)
            other_bytes[:-128].zero_()
            other_kv_bytes.fill_(0xA5)
        if index_out is not None:
            index_out.fill_(float("nan"))

    def verify(expected):
        main_ref, index_ref = expected
        if projected_split:
            assert torch.equal(q_out, q_plain[:, :main])
            assert torch.equal(index_out, q_plain[:, main:])
            assert torch.equal(index_out, index_ref)
        if native_q8:
            from test_q_b import rope_reference
            expected_q8 = rope_reference(q_plain[:, :main], positions, rope)
            assert torch.equal(q8.view(torch.uint8).cpu(), expected_q8.view(torch.uint8))
            other_layout()
            assert torch.all(q8_bytes[-128:] == 0xA5)
            assert torch.equal(q8_bytes, other_bytes)
            assert torch.equal(out_bytes, other_kv_bytes)
            if index_out is not None:
                assert torch.equal(index_out, q_plain[:, main:])
        # Numerical reductions may use different tiles; layout mismatches do not
        # satisfy these tolerances with independently generated weights and scales.
        bf16_main = None if native_q8 else q_out
        for actual, ref in ((bf16_main, main_ref), (bf16_main, q_plain[:, :main]),
                            (index_out, index_ref), (index_out, q_plain[:, main:])):
            if actual is not None:
                delta = (actual.float() - ref.float()).norm() / ref.float().norm()
                assert delta.item() < 0.005, delta
        assert torch.equal(ref_bytes, out_bytes)
        assert torch.equal(plain_bytes, out_bytes)
        mask = torch.ones(capacity, dtype=torch.bool, device="cuda")
        mask[slots[(slots >= first_slot) & (slots < capacity)].long()] = False
        cached = out_bytes[:, :page_size * 512].reshape(capacity, 512)
        assert torch.all(cached[mask] == 0xA5)
        assert bool((~mask).any()) == (capacity > first_slot)
        assert torch.all((cached[~mask] != 0xA5).any(dim=-1))
        assert torch.all(out_bytes[:, page_size * 512:] == 0xA5)
        assert torch.all(guard_q == 1024)
        if guard_index is not None:
            assert torch.all(guard_index == 1024)

    reset()
    candidate()
    projected_baseline()
    if check_accuracy:
        verify(reorder_baseline())
    elif benchmark:
        reorder_baseline()
    graphs = [torch.cuda.CUDAGraph() for _ in range(3)]
    with torch.cuda.graph(graphs[0]):
        expected = reorder_baseline()
    with torch.cuda.graph(graphs[1]):
        projected_baseline()
    with torch.cuda.graph(graphs[2]):
        candidate()
    if check_accuracy:
        result = q8.view(torch.uint8) if native_q8 else q_out
        old = result.clone()
        x[0].view(torch.uint8).copy_(x[0].view(torch.uint8).flip(1 if m == 1 else 0))
        x[1].copy_(x[1].flip(0) * 0.875)
        positions.add_(33).remainder_(len(rope))
        slots.copy_(slots.roll(17))
        reset()
        for graph in graphs:
            graph.replay()
        verify(expected)
        assert not torch.equal(old, result)
        replay_q = result.clone()
        replay_index = index_out.clone() if index_out is not None else None
        replay_cache = out_bytes.clone()
        reset()
        candidate()
        assert torch.equal(replay_q, result)
        assert index_out is None or torch.equal(replay_index, index_out)
        assert torch.equal(replay_cache, out_bytes)

    if benchmark:
        if native_q8:
            other_layout()
            other = torch.cuda.CUDAGraph()
            with torch.cuda.graph(other):
                other_layout()
            graphs = [other, graphs[2]] if projected_q8 else [graphs[2], other]
        samples = [[] for _ in graphs]
        for i in range(6):
            for offset in range(len(graphs)):
                index = (i + offset if i < 3 else i - offset) % len(graphs)
                graph = graphs[index]
                for _ in range(12):
                    graph.replay()
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(160):
                    graph.replay()
                stop.record()
                stop.synchronize()
                samples[index].append(start.elapsed_time(stop) * 1000 / 160)
        if native_q8:
            print(f"Rotated Q8 M={m} N={n}: packet {median(samples[0]):.2f}, "
                  f"projected {median(samples[1]):.2f} us; samples_us={samples}", flush=True)
            return
        ref_us, projected_us, candidate_us = (median(arm) for arm in samples)
        label = "projected split" if projected_split else "packet BF16"
        ref_label = "Indexer copy" if projected_split else "explicit reorder"
        print(f"Q-B M={m} N={n} K=1280: "
              f"{ref_label} {ref_us:.2f}, projected views {projected_us:.2f}, "
              f"{label} {candidate_us:.2f} us; samples_us={samples}", flush=True)


@pytest.mark.parametrize("with_indexer", [False, True])
@torch.inference_mode()
def test_packet_qkv_rotated_q8_replay(with_indexer):
    require_m890()
    from test_q_b import rope_reference

    m, main = 256, 32768
    g = torch.Generator().manual_seed(1917)

    def operand(rows, cols):
        return tuple(t.cuda() for t in fp8_operand((rows, cols), g))

    x, weight_a = operand(m, 5120), operand(1792, 5120)
    weight_b = operand(main + (4096 if with_indexer else 0), 1280)
    packet = deep_gemm.prepare_q_b_packet_weights(weight_b[0][:main], weight_b[1][:main])
    if with_indexer:
        packet = (
            torch.cat((packet[0].view(torch.uint8), weight_b[0][main:].view(torch.uint8)))
            .view(torch.float8_e4m3fn),
            torch.cat((packet[1], weight_b[1][main:])),
        )

    q_norm = torch.ones(1280, dtype=torch.bfloat16, device="cuda")
    kv_norm = torch.ones(512, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(m, dtype=torch.int32, device="cuda")
    angles = positions.float()[:, None] * torch.linspace(0.001, 0.03, 32, device="cuda")
    rope = torch.cat((angles.cos(), angles.sin()), dim=1)
    slots = positions.clone()
    slots[-2], slots[-1] = -1, m
    q = torch.empty((m, main), dtype=torch.bfloat16, device="cuda")
    q8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    kv = torch.empty((16, 16, 1, 512), dtype=q8.dtype, device="cuda")
    kv_q8 = torch.empty_like(kv)
    idx = torch.empty((m, 4096), dtype=q.dtype, device="cuda") if with_indexer else None
    idx_q8 = torch.empty_like(idx) if with_indexer else None

    def project(out, cache, index):
        deep_gemm.experimental.v41f_qkv_lora_uniform_fp8_packet_q_b(
            x, weight_a, packet, q_norm, kv_norm, positions, rope, slots, out, cache,
            1e-6, skip_slot_zero=True, index_q=index,
        )

    def reset():
        kv.view(torch.uint8).fill_(0xA5)
        kv_q8.view(torch.uint8).fill_(0xA5)

    def check():
        ref = rope_reference(q, positions, rope)
        assert torch.equal(q8.view(torch.uint8).cpu(), ref.view(torch.uint8))
        assert torch.equal(kv.view(torch.uint8), kv_q8.view(torch.uint8))
        cache_bytes = kv_q8.view(torch.uint8).view(m, 512)
        assert (cache_bytes[[0, m - 2, m - 1]] == 0xA5).all()
        assert (cache_bytes[1 : m - 2] != 0xA5).any()
        if with_indexer:
            assert torch.equal(idx, idx_q8)

    reset()
    project(q, kv, idx)
    project(q8, kv_q8, idx_q8)
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        project(q8, kv_q8, idx_q8)
    x[0].view(torch.uint8).copy_(x[0].view(torch.uint8).flip(0))
    positions.add_(17).remainder_(m)
    slots.copy_(slots.roll(7))
    reset()
    project(q, kv, idx)
    graph.replay()
    check()


def test_v41f_qkv_lora_mega_mhc():
    require_m890()
    run_case(129, 36864, cos_rows=73, cache_pages=10, slots_per_page=17,
             page_stride_bytes=8988, eps=1e-5, check_replay=True, check_producer=True)


def test_v41f_qkv_lora_factored_rms_overflow():
    require_m890()
    m, n = 129, 32768

    def first_element_pair(rows, columns, scale):
        values = torch.zeros((rows, columns), dtype=torch.bfloat16, device="cuda")
        values[0, 0] = 1
        scales = torch.full((rows, 1), scale, dtype=torch.float32, device="cuda")
        return values.to(torch.float8_e4m3fn), scales

    x = first_element_pair(m, 5120, 1e19)
    w_a = first_element_pair(1792, 5120, 1.)
    w_b = first_element_pair(n, 1280, 1.)
    norm_q = torch.full((1280,), 1e20, dtype=torch.bfloat16, device="cuda")
    norm_kv = torch.ones(512, dtype=torch.bfloat16, device="cuda")
    unused = torch.full((m,), -1, dtype=torch.int32, device="cuda")
    rope = torch.zeros((1, 64), device="cuda")
    q = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    cache = torch.empty((1, 1, 1, 528), dtype=torch.uint8, device="cuda")

    # The raw projected value times the weight overflows, but RMS-normalizing first is finite.
    deep_gemm.experimental.v41f_qkv_lora(x, w_a, w_b, norm_q, norm_kv, unused, rope, unused, q, cache, 1e-6)
    torch.testing.assert_close(q[0, 0].float(), norm_q[0].float() * (2 * 1280 ** 0.5), rtol=0.01, atol=0.)
    assert q.count_nonzero() == 1


def replay_v41f_qkv_lora(case, *, check_accuracy, benchmark=False):
    if case["data_type"] != torch.float8_e4m3fn:
        raise ValueError("V41fQkvLora requires data_type:fp8")
    packet = bool(case.get("packet_q_b", 0))
    split = bool(case.get("projected_split", 0))
    native_q8 = bool(case.get("native_q8", 0))
    if (split and packet) or (native_q8 and not packet and split != (case["n"] == 36864)):
        raise ValueError("Projected split is only valid with projected weights and requires Indexer Q")
    if packet or split or native_q8:
        if case.get("cache_slot_bytes", 512) != 512:
            raise ValueError("Packet and split Q-B require a 512-byte KV cache")
        return run_packet_case(
            case["m"], case["n"], cos_rows=case.get("cos_rows", 512),
            cache_pages=case.get("cache_pages"), slots_per_page=case.get("slots_per_page", 16),
            page_stride_bytes=case.get("page_stride_bytes"), eps=case.get("eps", 1e-6),
            skip_slot_zero=bool(case.get("skip_slot_zero", 0)),
            check_accuracy=check_accuracy, benchmark=benchmark, projected_split=split and not native_q8,
            native_q8=native_q8, projected_q8=native_q8 and not packet)
    return run_case(
        case["m"], case["n"], cos_rows=case.get("cos_rows"), cache_pages=case.get("cache_pages"),
        slots_per_page=case.get("slots_per_page", 8), page_stride_bytes=case.get("page_stride_bytes"),
        eps=case.get("eps", 1e-6), check_accuracy=check_accuracy, benchmark=benchmark,
        cache_slot_bytes=case.get("cache_slot_bytes", 528),
        skip_slot_zero=bool(case.get("skip_slot_zero", 0)),
    )


def run_case(m, n, *, cos_rows=None, cache_pages=None, slots_per_page=8,
             page_stride_bytes=None, eps=1e-6, check_accuracy=True, check_replay=False,
             check_producer=False, benchmark=False, cache_slot_bytes=528, skip_slot_zero=False):
    if cache_slot_bytes not in (512, 528) or (skip_slot_zero and cache_slot_bytes != 512):
        raise ValueError("expected 512B or 528B cache; skip_slot_zero applies only to 512B")
    uniform_fp8 = cache_slot_bytes == 512
    generator = torch.Generator().manual_seed(41)
    x = fp8_operand((m, 5120), generator, row_scales=[0., 1e-6][:m])
    w_a = fp8_operand((1792, 5120), generator)
    w_b = fp8_operand((n, 1280), generator)
    w_q_norm = (torch.rand(1280, generator=generator) + 0.5).bfloat16()
    w_kv_norm = (torch.rand(512, generator=generator) + 0.5).bfloat16()
    cos_rows = m if cos_rows is None else cos_rows
    positions = torch.arange(m, dtype=torch.int32).flip(0).remainder(cos_rows)
    angles = torch.randn((cos_rows, 32), generator=generator)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)

    page_slots = slots_per_page
    page_count = (m + page_slots - 1) // page_slots if cache_pages is None else cache_pages
    capacity = page_count * page_slots
    page_stride = cache_slot_bytes * page_slots + 12 if page_stride_bytes is None else page_stride_bytes
    sentinels = min(2, m - 1)
    num_slots = min(capacity, m - sentinels)
    slots = torch.full((m,), -1, dtype=torch.int32)
    selected_slots = torch.linspace(0, min(capacity, 2 ** 31) - 1, steps=num_slots, dtype=torch.float64)
    slots[:num_slots] = selected_slots.to(torch.int32)[torch.randperm(num_slots, generator=generator)]
    if sentinels == 2 and capacity < 2 ** 31:
        slots[-1] = capacity
    backing = torch.full((page_count, page_stride), 0xA5, device="cuda", dtype=torch.uint8)
    shape = (page_count, page_slots, 1, cache_slot_bytes)
    stride = (page_stride, cache_slot_bytes, cache_slot_bytes, 1)
    cache = backing.as_strided(shape, stride)
    if uniform_fp8:
        cache = cache.view(torch.float8_e4m3fn)
    if check_accuracy:
        q_storage = torch.empty(m * n + 128, device="cuda", dtype=torch.bfloat16)
        q = q_storage[:m * n].view(m, n)
        q.fill_(float("nan"))
        q_guard = q_storage[m * n:]
        q_guard.fill_(1024)
    else:
        q = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    operands = [tuple(t.cuda() for t in pair) for pair in (x, w_a, w_b)]
    row_args = [t.cuda() for t in (w_q_norm, w_kv_norm, positions, cos_sin, slots)]

    def run():
        if uniform_fp8:
            deep_gemm.experimental.v41f_qkv_lora_uniform_fp8(
                *operands, *row_args, q, cache, eps, skip_slot_zero=skip_slot_zero)
        else:
            deep_gemm.experimental.v41f_qkv_lora(*operands, *row_args, q, cache, eps)

    def report_benchmark():
        elapsed = bench(run)
        print(f" > Perf (M={m}, N={n}): {elapsed * 1e6:.2f} us")

    if not check_accuracy:
        return report_benchmark() if benchmark else run()

    a_reference = gemm_reference(x, w_a).float()
    projected = torch.empty((m, 1792), device="cuda", dtype=torch.bfloat16)
    deep_gemm.fp8_gemm_nt(operands[0], operands[1], projected)
    a = projected.cpu()
    a_error = (a.float() - a_reference).norm() / a_reference.norm().clamp_min(1e-10)
    assert a_error < 0.006, a_error
    keep_fp32 = m > 128 and not uniform_fp8
    qa = normalize(a[:, :1280], w_q_norm, eps, multiplier=1 if uniform_fp8 else 2,
                   keep_fp32=keep_fp32).float()
    maximum = qa.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
    qa_fp8 = (qa * (448.0 / maximum)).to(torch.float8_e4m3fn)
    q_reference = gemm_reference((qa_fp8, maximum * (1 / 448)), w_b).float()
    q_from_reference_qa = torch.empty_like(q)
    deep_gemm.fp8_gemm_nt((qa_fp8.cuda(), (maximum * (1 / 448)).cuda()), operands[2], q_from_reference_qa)
    expected_q = q_from_reference_qa.cpu().float()
    assert (q_reference - expected_q).norm() < 0.004 * q_reference.norm().clamp_min(1e-10)
    expected_kv, expected_scale = cache_reference(a[:, 1280:], w_kv_norm, cos_sin, positions, eps,
                                                  keep_fp32=keep_fp32, uniform_fp8=uniform_fp8)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    stream.synchronize()
    eager_q, eager_cache = q.cpu().clone(), backing.cpu().clone()
    assert torch.isfinite(eager_q).all()
    for sl in (slice(0, 32768), slice(32768, n)):
        if sl.start != sl.stop:
            actual, expected = eager_q[:, sl].float(), expected_q[:, sl]
            relative_error = (actual - expected).norm() / expected.norm().clamp_min(1e-10)
            assert relative_error < 0.01, relative_error
    assert eager_q[0].count_nonzero() == 0

    untouched = torch.ones_like(eager_cache, dtype=torch.bool)
    valid_rows = (slots >= int(skip_slot_zero)) & (slots < capacity)
    valid_slots = slots[valid_rows].long()
    page_ids, page_offsets = valid_slots // page_slots, valid_slots % page_slots
    cache_view = eager_cache.as_strided(shape, stride)
    actual = cache_view[page_ids, page_offsets, 0]
    for page, col in zip(page_ids.tolist(), page_offsets.tolist()):
        start = col * cache_slot_bytes
        untouched[page, start:start + cache_slot_bytes] = False
    assert torch.all(eager_cache[untouched] == 0xA5)
    if not uniform_fp8:
        assert torch.equal(actual[:, 512:], expected_scale[valid_rows])
        assert torch.equal(actual[:2, :512], expected_kv[:min(2, num_slots)])

    # The SWA consumer addresses slots independently and expands the UE8M0
    # exponent before consuming the E4M3 data.
    exponents = 1.0 if uniform_fp8 else (actual[:, 512:].float() - 127).exp2().unsqueeze(-1)
    actual_kv = actual[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(-1, 16, 32)
    reference_kv = expected_kv[valid_rows].contiguous().view(torch.float8_e4m3fn).float().view(-1, 16, 32)
    # FP32 reduction order can move a value across an FP8 rounding boundary.
    errors = ((actual_kv - reference_kv) * exponents).flatten(1).norm(dim=1)
    assert torch.all(errors <= 0.02 * (reference_kv * exponents).flatten(1).norm(dim=1))

    if benchmark:
        report_benchmark()

    if check_replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        q.fill_(float("nan"))
        backing.fill_(0xA5)
        graph.replay()
        assert torch.equal(q.cpu(), eager_q)
        assert torch.equal(backing.cpu(), eager_cache)

        # Update tensors in place so the captured pointers and capacities stay fixed.
        operands[0][0].view(torch.uint8).copy_(operands[0][0].view(torch.uint8).flip(0))
        if m == 1:
            operands[0][0].view(torch.uint8).fill_(0x38)
            operands[0][1].fill_(0.125)
        row_args[2].add_(1).remainder_(cos_rows)
        row_args[4].copy_(row_args[4].roll(1))
        backing.fill_(0xA5)
        run()
        new_q, new_cache = q.clone(), backing.clone()
        assert not torch.equal(new_q.cpu(), eager_q)
        assert not torch.equal(new_cache.cpu(), eager_cache)
        q.fill_(float("nan"))
        backing.fill_(0xA5)
        graph.replay()
        assert torch.equal(q, new_q)
        assert torch.equal(backing, new_cache)

    if check_producer:
        from test_mega_mhc import make_case

        mhc_args, mhc_outputs, _ = make_case(
            tokens=m, hidden=5120, sf_layout="token", store_bf16=False, mode="shifted")
        deep_gemm.mega_mhc(**mhc_args, **mhc_outputs)
        operands[0] = mhc_outputs["y_fp8"], mhc_outputs["y_token_sf"]
        # A sparse Q-B fixture gives distinct column markers on both sides of
        # the main/indexer boundary and detects a write-back permutation.
        columns = [0, 32767] if n == 32768 else [0, 32767, 32768, n - 1]
        rows = torch.zeros((n, 1280), dtype=torch.float32)
        rows[columns, 17] = torch.arange(1, len(columns) + 1, dtype=torch.float32)
        weights = rows.to(torch.float8_e4m3fn).cuda(), torch.ones_like(operands[2][1])
        operands[2] = weights
        backing.fill_(0xA5)
        run()
        q_columns = q[:, columns]
        assert q.count_nonzero() == q_columns.count_nonzero()
        assert q_columns[:, 0].count_nonzero() > 0
        expected = (q_columns[:, :1].float() * torch.arange(
            1, len(columns) + 1, device=q.device)).bfloat16()
        torch.testing.assert_close(q_columns, expected, rtol=0.008, atol=0)

    assert torch.all(q_guard == 1024)
