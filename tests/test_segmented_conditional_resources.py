"""Resource-policy boundaries, K tails, and current-metadata graph replay.

Random-value acceptance uses the repository's existing Sail FP8 criterion.
Exact comparisons below check dispatch identity or exactly representable
metadata semantics; they do not add a stricter random numerical threshold.
"""
import pytest
import torch
import deep_gemm as dg
from deep_gemm.utils.math import per_token_cast_to_fp8, per_block_cast_to_fp8
from segmented_accuracy import assert_fp8_close


@pytest.fixture(autouse=True)
def require_resource_domain():
    if dg.get_num_sms() != 39:
        pytest.skip('These resource-policy tests target the validated 39-CU board')


def pack(exponents):
    words = exponents.contiguous().view(torch.int32)
    result = torch.empty_strided(
        words.shape, (1, (words.size(0) + 3) // 4 * 4),
        dtype=torch.int32, device='cuda')
    return result.copy_(words)


def inputs(m, n, k):
    x = torch.randn(m, k, dtype=torch.bfloat16,
                    generator=torch.Generator().manual_seed(677))
    w = torch.randn(n, k, dtype=torch.bfloat16,
                    generator=torch.Generator().manual_seed(173))
    aq, sa = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32)
    bq, sb = per_block_cast_to_fp8(w, use_ue8m0=True, gran_k=32)
    sb = sb.repeat_interleave(32, dim=0)[:n].contiguous()
    sa = pack((sa.float().view(torch.int32) >> 23).to(torch.uint8))
    sb = pack((sb.float().view(torch.int32) >> 23).to(torch.uint8))
    storage = torch.full((m, k // 256, 384), float('nan'),
                         dtype=aq.dtype, device='cuda')
    a = storage[:, :, :256].copy_(aq.cuda().reshape(m, -1, 256))
    return (a, sa), (bq.cuda(), sb), x.cuda() @ w.cuda().T


@pytest.mark.parametrize('explicit', [True, False])
def test_m_group_cache_key_and_replay(explicit, monkeypatch):
    monkeypatch.setenv('DG_SEGMENTED_CE_CACHE', '1')
    for m in [33, 67, 95, 159, 33, 67]:
        a, b, reference = inputs(m, 6144, 768)
        out = torch.empty_like(reference)

        def call():
            if explicit:
                dg.experimental.fp8_gemm_nt_segmented_k256_fused(
                    a, b, out, (39, 32, 32, 128, 16, 16, 3, (0, 0, 0)))
            else:
                dg.experimental.fp8_gemm_nt_segmented_k256(a, b, out)

        call()
        assert_fp8_close(out, reference)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        out.fill_(float('nan'))
        graph.replay()
        assert_fp8_close(out, reference)


@pytest.mark.parametrize('n,k,bm,wm,wn,rows', [
    (11520, 3072, 96, 32, 32, [63, 67, 83, 96, 99, 129, 67]),
    (14080, 6144, 80, 16, 64, [63, 65, 71, 77, 80, 81, 95, 65]),
])
def test_public_tile_boundary_and_replay(n, k, bm, wm, wn, rows, monkeypatch):
    monkeypatch.setenv('DG_SEGMENTED_B_PANEL', '1')
    for m in rows:
        a, b, reference = inputs(m, n, k)
        out = torch.empty_like(reference)

        def call():
            dg.experimental.fp8_gemm_nt_segmented_k256(a, b, out)

        call()
        assert_fp8_close(out, reference)
        if 64 < m <= bm:
            explicit = torch.empty_like(out)
            dg.experimental.fp8_gemm_nt_segmented_k256_fused(
                a, b, explicit, (39, bm, 64, 128, wm, wn, 2, (0, 0, 0)))
            assert torch.equal(out, explicit), 'Public path must match its explicit tile'
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        out.fill_(float('nan'))
        graph.replay()
        assert_fp8_close(out, reference)


CONFIGS = [
    (39, 64, 128, 128, 32, 32, 2, (0, 0, 0)),
    (39, 144, 64, 128, 48, 32, 2, (0, 0, 0)),
    (39, 160, 64, 128, 32, 32, 2, (0, 0, 0)),
    (39, 160, 64, 128, 80, 16, 2, (0, 0, 0)),
    (39, 96, 64, 128, 32, 32, 2, (0, 0, 0)),
    (39, 80, 64, 128, 16, 64, 2, (0, 0, 0)),
]


@pytest.mark.parametrize('config', CONFIGS)
@pytest.mark.parametrize('m,k', [(31, 256), (65, 768), (145, 2304), (161, 2304)])
def test_two_stage_tile_tails(config, m, k):
    a, b, reference = inputs(m, 256, k)
    out = torch.empty_like(reference)
    dg.experimental.fp8_gemm_nt_segmented_k256_fused(a, b, out, config)
    assert_fp8_close(out, reference)


def check_current_metadata(m, n, k, config=None):
    a = torch.ones(m, k // 256, 384, device='cuda',
                   dtype=torch.float8_e4m3fn)[:, :, :256]
    b = torch.ones(n, k, device='cuda', dtype=a.dtype)
    sa = pack(torch.full((m, k // 32), 127, dtype=torch.uint8))
    sb = pack(torch.full((n, k // 32), 127, dtype=torch.uint8))
    out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)

    def call():
        if config is None:
            dg.experimental.fp8_gemm_nt_segmented_k256((a, sa), (b, sb), out)
        else:
            dg.experimental.fp8_gemm_nt_segmented_k256_fused(
                (a, sa), (b, sb), out, config)

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    graph.replay()
    assert torch.all(out == k)
    # Replay must observe both an A tail and a B group becoming unsafe.
    for operand, index, is_a in [(sa, m - 1, True), (sb, 33, False)]:
        operand[index, -1] = -1
        graph.replay()
        mask = torch.zeros(m, n, device='cuda', dtype=torch.bool)
        if is_a:
            mask[index, :] = True
        else:
            mask[:, index] = True
        assert torch.equal(torch.isnan(out), mask)
        assert torch.all(out[~mask] == k)
        operand[index, -1] = 0x7f7f7f7f
        graph.replay()
        assert torch.all(out == k)
    # Test current unequal/equal N32 groups and the final N32 group.
    for start, end in [(33, 34), (32, 64), (n - 32, n)]:
        sb[start:end, -1] = 0x80808080 - 2**32
        graph.replay()
        expected = torch.full_like(out, k)
        expected[:, start:end] += 128
        assert torch.equal(out, expected)
        sb[start:end, -1] = 0x7f7f7f7f
        graph.replay()
        assert torch.all(out == k)


@pytest.mark.parametrize('config', CONFIGS)
def test_two_stage_current_metadata(config):
    check_current_metadata(161, 256, 2304, config)


@pytest.mark.parametrize('m,n,k', [
    (83, 11520, 3072), (71, 14080, 6144), (135, 11520, 6144),
])
def test_public_current_metadata(m, n, k, monkeypatch):
    monkeypatch.setenv('DG_SEGMENTED_B_PANEL', '1')
    check_current_metadata(m, n, k)
