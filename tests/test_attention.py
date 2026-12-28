import random
from unittest import TestCase

import torch

import deep_gemm
from utils import test_mqa_logits, test_paged_mqa_logits, test_sparse_mqa_logits, set_acc_check, parse_deepgemm_string_re
from utils import is_ppu1v5_device, get_arch_version
from utils import per_token_cast_to_fp4, cast_back_from_fp4, kv_cache_cast_to_fp4, ref_paged_mqa_logits, calc_diff
from utils import kv_cache_cast_to_fp8
from utils import (check_paged_sparse_metadata, decode_sparse_metadata, make_sparse_kv_block_indices,
                   ref_sparse_metadata, ref_sparse_mqa_logits, verify_sparse_metadata)

def test_ks_ke(check_accuracy=True):
    if is_ppu1v5_device():
        print('Skipping INT8 numeric test: M890 does not support INT8 indexer')
        return
    # Single INT8 case: seq_len_q=1 with ks != 0, manually constructed (not via test_mqa_logits).
    # Verifies the kernel correctly offsets into KV when the valid window does not start at 0.
    # Only q[0, 0, 0]=1 and k[4, 0]=5 are non-zero, so logits[0, 4] = relu(1*5) * 1 * 1 = 5.
    print('Testing INT8 MQA Logits (seq_len_q=1, ks!=0):')
    sq, nh, hd = 1, 32, 128
    skv = 6
    q = torch.zeros((sq, nh, hd), device='cuda', dtype=torch.int8)
    k = torch.zeros((skv, hd), device='cuda', dtype=torch.int8)
    k_scale = torch.ones(skv, device='cuda', dtype=torch.float32)
    weights = torch.ones((sq, nh), device='cuda', dtype=torch.float32)
    q[0, 0, 0] = 1
    k[4, 0] = 5
    # ks != 0: only KV token 4 is within [ks, ke)
    ks = torch.tensor([4], device='cuda', dtype=torch.int32)
    ke = torch.tensor([5], device='cuda', dtype=torch.int32)
    # Reference: logits = (relu(q·k) * weights).sum(heads) * k_scale
    scores = torch.matmul(q.float(), k.float().T)            # [1, 32, 6]
    ref = (scores.relu() * weights[:, :, None]).sum(dim=1)  # [1, 6]
    ref = ref * k_scale[None, :]
    actual = deep_gemm.int8_mqa_logits(q, (k, k_scale), weights, ks, ke, clean_logits=False)
    if not check_accuracy:
        return
    torch.testing.assert_close(actual[0, 4].float(), ref[0, 4].float(), rtol=1e-3, atol=1e-3)
    print(f'  INT8 ks!=0 case: expected[0,4]={ref[0, 4].item():.4f}, actual[0,4]={actual[0, 4].item():.4f}')
    print("Passed\n")


def test_per_layer_cache_view(check_accuracy=True):
    if is_ppu1v5_device():
        print('Skipping INT8 cache-view test: M890 does not support INT8 indexer')
        return
    num_kv_blocks, block_kv, num_heads, head_dim = 8, 64, 32, 128
    num_layers = 4
    max_context_len = num_kv_blocks * block_kv

    v = (torch.arange(max_context_len) % 7 + 1).float()
    s = 0.001 * (1 + torch.arange(max_context_len).float())
    k = torch.full((max_context_len, head_dim), 0).to(torch.int8)
    k[:] = v.to(torch.int8).unsqueeze(1)
    page = torch.cat([k.view(torch.uint8).reshape(num_kv_blocks, block_kv * head_dim),
                      torch.from_numpy(s.numpy().astype('<f4')).view(torch.uint8).reshape(num_kv_blocks, block_kv * 4)],
                     dim=1).cuda()

    q = torch.ones(1, 1, num_heads, head_dim, device='cuda').to(torch.int8)
    weights = torch.full((1, num_heads), 1.0 / num_heads, device='cuda')
    block_table = torch.arange(num_kv_blocks, dtype=torch.int32, device='cuda').unsqueeze(0)
    context_lens = torch.full((1, 1), max_context_len, dtype=torch.int32, device='cuda')
    schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens, block_kv, deep_gemm.get_num_sms(),
        metadata_extra=(1, num_heads, head_dim, torch.int8))

    def check(fused_kv_cache):
        logits = deep_gemm.int8_paged_mqa_logits(
            q, fused_kv_cache, weights, context_lens, block_table, schedule_meta,
            max_context_len, clean_logits=False)
        if check_accuracy:
            valid = int((((logits.float().cpu()[0] / (head_dim * v * s)) - 1).abs() < 0.005).sum())
            assert valid == max_context_len

    fused_kv_cache = torch.zeros(num_kv_blocks, block_kv * (head_dim + 4),
                                 dtype=torch.uint8, device='cuda')
    fused_kv_cache.copy_(page)
    check(fused_kv_cache.view(num_kv_blocks, block_kv, 1, head_dim + 4))

    fused_kv_cache = torch.zeros(num_kv_blocks, num_layers, block_kv * (head_dim + 4),
                                 dtype=torch.uint8, device='cuda')
    fused_kv_cache[:, 3, :] = page
    fused_kv_cache = fused_kv_cache[:, 3].view(num_kv_blocks, block_kv, 1, head_dim + 4)
    assert fused_kv_cache.view(num_kv_blocks, block_kv, head_dim + 4).storage_offset() \
        == 3 * block_kv * (head_dim + 4)
    check(fused_kv_cache)


def test_paged_int8_page_boundaries():
    if is_ppu1v5_device():
        print('Skipping INT8 numeric test: M890 does not support INT8 indexer')
        return
    # Reject page32 on 810E until actlize fixes cross-cube TSM addressing.
    # Token-distinct exact scores validate supported layouts without BF16 rounding noise.
    context_lens = torch.tensor([31, 32, 33, 64, 65, 127], device='cuda', dtype=torch.int32)[:, None]
    batch_size, head_dim, max_context_len = context_lens.size(0), 128, 128
    values = (torch.arange(max_context_len, device='cuda', dtype=torch.int32) % 17 + 1).to(torch.int8)
    k = values[:, None].expand(max_context_len, head_dim).contiguous()
    scales = torch.ones(max_context_len, device='cuda', dtype=torch.float32)
    valid = torch.arange(max_context_len, device='cuda')[None, :] < context_lens
    for num_heads in (32, 64):
        q = torch.ones(batch_size, 1, num_heads, head_dim, device='cuda', dtype=torch.int8)
        reference = values.float()[None, :].expand(batch_size, -1) * (num_heads * head_dim)
        for page_kv in (32, 64, 128):
            pages = max_context_len // page_kv
            permutation = torch.arange(pages - 1, -1, -1, device='cuda', dtype=torch.int64)
            page_bytes = torch.cat((k.view(torch.uint8).view(pages, page_kv * head_dim),
                                    scales.view(torch.uint8).view(pages, page_kv * 4)), dim=1)
            cache = page_bytes[permutation].view(pages, page_kv, 1, head_dim + 4)
            block_table = permutation.to(torch.int32)[None, :].expand(batch_size, -1).contiguous()
            if page_kv == 32 and torch.cuda.get_device_capability() == (8, 0):
                def expect_page32_rejection(call):
                    try:
                        call()
                    except RuntimeError as error:
                        assert 'actlize TSM cross-cube' in str(error), str(error)
                    else:
                        raise AssertionError('810E page32 must be rejected')
                expect_page32_rejection(lambda: deep_gemm.get_paged_mqa_logits_metadata(
                    context_lens, page_kv, deep_gemm.get_num_sms(),
                    metadata_extra=(1, num_heads, head_dim, torch.int8)))
                # A schedule from a supported page size must not bypass the compute guard.
                metadata = deep_gemm.get_paged_mqa_logits_metadata(
                    context_lens, 64, deep_gemm.get_num_sms(),
                    metadata_extra=(1, num_heads, head_dim, torch.int8))
                for dtype in (torch.float32, torch.bfloat16):
                    weights = torch.ones(batch_size, num_heads, device='cuda', dtype=dtype)
                    expect_page32_rejection(lambda: deep_gemm.int8_paged_mqa_logits(
                        q, cache, weights, context_lens, block_table, metadata, max_context_len))
                continue
            metadata = deep_gemm.get_paged_mqa_logits_metadata(
                context_lens, page_kv, deep_gemm.get_num_sms(),
                metadata_extra=(1, num_heads, head_dim, torch.int8))
            for dtype in (torch.float32, torch.bfloat16):
                weights = torch.ones(batch_size, num_heads, device='cuda', dtype=dtype)
                logits = deep_gemm.int8_paged_mqa_logits(
                    q, cache, weights, context_lens, block_table, metadata,
                    max_context_len)
                assert logits.dtype == dtype
                torch.testing.assert_close(logits[valid].float(), reference[valid], rtol=0, atol=0)
    torch.cuda.synchronize()
    print('PASS: INT8 paged boundaries, permuted pages, H32/H64, FP32/BF16')


def test_mqa_logits_loop():
    print('Testing MQA Logits:')
    data_types = ['fp8', 'fp4'] if is_ppu1v5_device() else ['int8']
    for data_type in data_types:
        for seq_len in (2048, 4096):
            for num_heads, head_dim in [(32, 128), (64, 128)]:
                if data_type == 'fp4' and num_heads != 64:
                    continue
                for seq_len_kv in (4096, 8192, 16384, 32768, 65536, 131072):
                    do_check = seq_len_kv < 32768
                    case = f'MqaLogits,data_type:{data_type},seq_len_q:{seq_len},seq_len_kv:{seq_len_kv},num_heads:{num_heads},head_dim:{head_dim}'
                    set_acc_check(do_check)
                    test_mqa_logits(parse_deepgemm_string_re(case))
                    if do_check and data_type == 'int8':
                        test_mqa_logits(parse_deepgemm_string_re(case + ',weights_dtype:bf16'))
    cases = [
        # Compressed logits and optional BF16 INT8 output.
        'MqaLogits,data_type:int8,seq_len_q:4096,seq_len_kv:8192,num_heads:64,head_dim:128,compressed_logits:1',
        'MqaLogits,data_type:int8,seq_len_q:1024,seq_len_kv:4096,num_heads:32,head_dim:128,weights_dtype:bf16',
    ]
    if is_ppu1v5_device():
        cases.extend([
            'MqaLogits,data_type:fp8,seq_len_q:1,seq_len_kv:389,num_heads:8,head_dim:64',
            'MqaLogits,data_type:fp8,seq_len_q:5,seq_len_kv:389,num_heads:8,head_dim:128,compressed_logits:1',
        ])
    for case in cases:
        if is_ppu1v5_device() and 'data_type:int8' in case:
            continue
        set_acc_check(True)
        test_mqa_logits(parse_deepgemm_string_re(case))
    print("Passed\n")


def _compressed_mqa_windows():
    # The first Q block has a full interior with partial prefix/suffix;
    # later blocks cover empty/disjoint windows and a partial Q tail.
    starts = [3, 7, 5, 9, 0, 63, 64, 65, 511, 512, 513, 1023, 1024]
    ends = [1025, 1029, 1030, 1027, 0, 64, 65, 129, 512, 768, 1025, 1024, 1031]
    return starts, ends


def test_mqa_compressed_boundaries():
    starts, ends = _compressed_mqa_windows()
    nq, nk, dim = len(starts), max(ends), 128
    width = max(end - start for start, end in zip(starts, ends))
    ks = torch.tensor(starts, device='cuda', dtype=torch.int32)
    ke = torch.tensor(ends, device='cuda', dtype=torch.int32)
    valid = torch.arange(width, device='cuda')[None, :] < (ke - ks)[:, None]
    if is_ppu1v5_device():
        fn, qk_dtype = deep_gemm.fp8_mqa_logits, torch.float8_e4m3fn
        output_dtypes = (torch.float32,)
    else:
        fn, qk_dtype = deep_gemm.int8_mqa_logits, torch.int8
        output_dtypes = (torch.float32, torch.bfloat16)

    for heads in ((8, 32, 64) if is_ppu1v5_device() else (32, 64)):
        q = torch.randint(-8, 9, (nq, heads, dim), device='cuda').to(torch.float32).to(qk_dtype)
        k = torch.randint(-8, 9, (nk, dim), device='cuda').to(torch.float32).to(qk_dtype)
        scales = torch.rand(nk, device='cuda') / 64 + 1 / 128
        scores = torch.einsum('qhd,kd->qhk', q.float(), k.float()).relu()
        for dtype in output_dtypes:
            weights = torch.rand(nq, heads, device='cuda').to(dtype) / 16
            # The C++ API allocates logits with torch::empty. Poison that
            # allocation so writes past each compressed row's end are observable.
            deterministic = torch.are_deterministic_algorithms_enabled()
            warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
            fill = torch.utils.deterministic.fill_uninitialized_memory
            try:
                torch.use_deterministic_algorithms(True)
                torch.utils.deterministic.fill_uninitialized_memory = True
                logits = fn(q, (k, scales), weights, ks, ke, max_seqlen_k=width)
            finally:
                torch.utils.deterministic.fill_uninitialized_memory = fill
                torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

            reference = (scores * weights.float()[:, :, None]).sum(1) * scales
            expected = torch.cat([reference[i, start:end]
                                  for i, (start, end) in enumerate(zip(starts, ends))])
            actual = logits[valid]
            assert logits.dtype == dtype and logits.shape == (nq, width)
            assert torch.isnan(logits[~valid]).all(), (qk_dtype, dtype, heads)
            assert torch.isfinite(actual).all(), (qk_dtype, dtype, heads)
            diff = calc_diff(actual, expected)
            assert diff < 1e-3, (qk_dtype, dtype, heads, diff)
            print('PASS compressed MQA writeback', qk_dtype, dtype, heads, flush=True)


def test_fp4_mqa_compressed_boundaries():
    if not is_ppu1v5_device():
        return
    torch.manual_seed(0)
    base_starts, base_ends = _compressed_mqa_windows()
    # H32 uses 8 rows (256x256) or 16 rows (512x128) per CTA; keep interior nonempty + Q tail.
    base_starts[4:4] = [11, 6, 13, 2]
    base_ends[4:4] = [1028, 1026, 1030, 1029]
    wide_starts = [3, 7, 5, 9, 11, 6, 13, 2, 0, 63, 64, 65, 511, 512, 8191, 8192, 1023, 1024, 8189]
    wide_ends = [8705, 8709, 8710, 8707, 8708, 8706, 8710, 8709, 0, 64, 65, 8257, 512, 8448, 8711, 8711, 1024, 1031, 8711]
    # Partial Q and KV tiles with unaligned starts; all three probes see >= 75% of K.
    tile_starts = [1 + 2 * (i % 13) for i in range(17)]
    tile_ends = [4099 - (i * 17 % 101) for i in range(17)]
    for label, starts, ends in (('short', base_starts, base_ends), ('wide', wide_starts, wide_ends),
                                ('output_tiles', tile_starts, tile_ends),
                                ('output_tiles_min', [0] * 17, [2048] * 17),
                                ('small_q_64k', [0] * 16, [65536] * 16),
                                ('small_q_long_kv', [0] * 16, [131072] * 16)):
        nq, nk, dim = len(starts), max(ends), 128
        ks = torch.tensor(starts, device='cuda', dtype=torch.int32)
        ke = torch.tensor(ends, device='cuda', dtype=torch.int32)
        valid = torch.arange(nk, device='cuda')[None, :] < (ke - ks)[:, None]
        for heads in (32, 64):
            q = torch.randn(nq * heads, dim, device='cuda', dtype=torch.bfloat16)
            k = torch.randn(nk, dim, device='cuda', dtype=torch.bfloat16)
            qp, qs = per_token_cast_to_fp4(q, use_ue8m0=True, gran_k=32,
                                           use_packed_ue8m0=True)
            kp, sf = per_token_cast_to_fp4(k, use_ue8m0=True, gran_k=32,
                                           use_packed_ue8m0=True)
            qr = cast_back_from_fp4(qp, qs, gran_k=32, use_packed_ue8m0=True)
            kr = cast_back_from_fp4(kp, sf, gran_k=32, use_packed_ue8m0=True)
            weights = torch.randn(nq, heads, device='cuda', dtype=torch.bfloat16)
            deterministic = torch.are_deterministic_algorithms_enabled()
            warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
            fill = torch.utils.deterministic.fill_uninitialized_memory
            try:
                torch.use_deterministic_algorithms(True)
                torch.utils.deterministic.fill_uninitialized_memory = True
                logits = deep_gemm.fp8_fp4_mqa_logits(
                    (qp.view(nq, heads, dim // 2), qs.view(nq, heads)),
                    (kp, sf.view(nk)), weights, ks, ke, nk)
            finally:
                torch.utils.deterministic.fill_uninitialized_memory = fill
                torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            reference = (torch.einsum('qhd,kd->qhk', qr.float().view(nq, heads, dim),
                                      kr.float()).relu() * weights.float()[:, :, None]).sum(1)
            actual = torch.cat([logits[i, :end - start]
                                for i, (start, end) in enumerate(zip(starts, ends))])
            expected = torch.cat([reference[i, start:end]
                                  for i, (start, end) in enumerate(zip(starts, ends))])
            assert torch.isnan(logits[~valid]).all(), (label, heads)
            assert torch.isfinite(actual).all(), (label, heads)
            diff = calc_diff(actual, expected)
            assert diff < 1e-3, (label, heads, diff)
    print('PASS: FP4 compressed MQA short & wide (512x128) interior, boundaries and Q tail')


def test_fp4_mqa_packed_replay():
    if not is_ppu1v5_device():
        return
    # On 39 CUs, 507 Q tiles occupy three 156-CTA waves plus a 39-tile tail.
    # Keep the graph fixed while changing from a packed tail to uniform KV splits.
    nq, nk, heads, dim = 8112, 8192, 32, 128

    def fp4(rows):
        x = torch.randn(rows, dim, dtype=torch.bfloat16, device='cuda')
        return per_token_cast_to_fp4(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)

    qp, qs = fp4(nq * heads)
    q = qp.view(nq, heads, dim // 2), qs.view(nq, heads)
    kp, sf = fp4(2 * nk)
    weights = torch.randn(nq, heads, device='cuda', dtype=torch.bfloat16)
    rows = torch.arange(nq, device='cuda', dtype=torch.int32)
    starts = rows // 4096 * nk
    ends = starts + nk - (4095 - rows % 4096) // 16

    def score(sl):
        return deep_gemm.fp8_fp4_mqa_logits(
            (q[0][sl], q[1][sl]), (kp, sf.view(-1)), weights[sl], starts[sl], ends[sl], nk)

    score(slice(None))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = score(slice(None))
    for skew in (False, True):
        if skew:
            ends[::3] = starts[::3] + nk // 4
        logits.fill_(float('nan'))
        graph.replay()
        # Both chunks stay below the single-ring threshold on M890P.
        ref = torch.cat([score(slice(0, 4096)), score(slice(4096, None))])
        valid = torch.arange(nk, device='cuda')[None, :] < (ends - starts)[:, None]
        assert torch.equal(logits.view(torch.int16)[valid], ref.view(torch.int16)[valid]), skew


def _check_paged_metadata_scan():
    # Exercise the legacy two-column scan, not the request-grouped FP4 path.
    # Fixed splits for DSA (64), FP4 AVG (256) and FP8 AVG (128).
    configs = [(1, 64, torch.float8_e4m3fn if is_ppu1v5_device() else torch.int8, 64)]
    if is_ppu1v5_device():
        configs.append((3, 4, torch.int8, 256))
        configs.append((4, 4, torch.float8_e4m3fn, 128))
    for next_n, heads, dtype, split in configs:
        # Partial warp, full scan, full scan + cross-warp tail, and carried sum.
        for batch in (1, 33, 1024, 1057, 2081):
            row = torch.arange(batch, dtype=torch.int64)
            lengths = torch.empty((batch, next_n), dtype=torch.int32, device='cuda')
            for phase in range(6):
                last = ((row * 37 + phase * 13) % 129) * split + (row + phase) % 3 - 1
                last.clamp_(min=0)
                if batch > 1:
                    last[row % 11 == 0] = 0
                if phase >= 4:
                    last.zero_()
                    if phase == 4:
                        last[1:4] = 1  # Fewer tasks than workers; repeated endpoints.
                host = torch.stack([(last - next_n + 1 + n).clamp_min(0)
                                    for n in range(next_n)], dim=1).to(torch.int32)
                lengths.copy_(host)
                metadata = deep_gemm.get_paged_mqa_logits_metadata(
                    lengths, 64, deep_gemm.get_num_sms(),
                    metadata_extra=(next_n, heads, 128, dtype))
                assert metadata.ndim == 2 and metadata.shape[1] == 2
                workers = metadata.shape[0] - 1
                prefix = ((host[:, -1].long() + split - 1) // split).cumsum(0)
                quotient, remainder = divmod(int(prefix[-1]), workers)
                worker = torch.arange(workers + 1)
                cuts = worker * quotient + worker.clamp_max(remainder)
                # Strict upper bound skips zero-work rows, including the final sentinel.
                query = torch.searchsorted(prefix, cuts, right=True)
                previous = torch.cat((torch.zeros(1, dtype=torch.int64), prefix))[query]
                expected = torch.stack((query, cuts - previous), dim=1).to(torch.int32)
                assert torch.equal(metadata.cpu(), expected), (batch, next_n, dtype, phase)
    print('PASS: paged metadata full/tail scans, carried sums and zero-work endpoints', flush=True)


def test_paged_mqa_metadata_scan():
    import os
    from pathlib import Path
    import shlex
    import subprocess
    import sys
    import tempfile

    _check_paged_metadata_scan()
    # A timing-only perturbation makes the missing write-side barrier observable.
    # Isolate the compiler wrapper/cache so other tests keep the production JIT.
    with tempfile.TemporaryDirectory(prefix='deepgemm-metadata-scan-') as directory:
        root = Path(directory)
        header = root / 'delayed_sync.cuh'
        header.write_text(r'''
#include <ppu_include.hpp>
__device__ __forceinline__ void metadata_scan_test_sync() {
    __syncthreads();
    if ((threadIdx.x / 32) % 2 == 0) {
        const auto start = clock64();
        while (clock64() - start < 4096) {}
    }
}
#define __syncthreads metadata_scan_test_sync
''')
        wrapper = root / 'hgcc'
        compiler = shlex.quote(str(Path(deep_gemm.PPU_HOME) / 'bin/hgcc'))
        wrapper.write_text('#!/bin/sh\n'
                           f'if [ "$1" = "--version" ]; then exec {compiler} "$@"; fi\n'
                           f'exec {compiler} -include {shlex.quote(str(header))} "$@"\n')
        wrapper.chmod(0o700)
        env = os.environ.copy()
        env.update(DG_JIT_HGCC_COMPILER=str(wrapper), DG_JIT_USE_HGRTC='0',
                   DG_JIT_CACHE_DIR=str(root / 'cache'))
        env.pop('HGGC_WARM_UP', None)
        result = subprocess.run(
            [sys.executable, '-c',
             'import sys; '
             'sys.path[:] = sys.argv[1:]; '
             'from test_attention import _check_paged_metadata_scan; _check_paged_metadata_scan()',
             *sys.path],
            env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        assert result.returncode == 0, result.stdout
        print(result.stdout, end='')


def test_paged_mqa_logits_loop():
    print('Testing Paged MQA Logits:')
    data_types = ['fp8', 'fp4'] if is_ppu1v5_device() else ['int8']
    for data_type in data_types:
        for batch_size, next_n in [(1, 1), (64, 1), (128, 1)]:
            for num_heads, head_dim in [(32, 128), (64, 128)]:
                if data_type == 'fp4' and num_heads != 64:
                    continue
                for avg_kv in (8192, 32768):
                    do_check = avg_kv < 32768
                    case = f'PagedMqaLogits,data_type:{data_type},batch_size:{batch_size},next_n:{next_n},avg_context_len:{avg_kv},num_heads:{num_heads},head_dim:{head_dim}'
                    set_acc_check(do_check)
                    test_paged_mqa_logits(parse_deepgemm_string_re(case))
                    if do_check and data_type == 'int8':
                        test_paged_mqa_logits(parse_deepgemm_string_re(case + ',weights_dtype:bf16'))
    cases = [
        # Empty contexts and optional BF16 INT8 logits.
        'PagedMqaLogits,data_type:int8,batch_size:4,next_n:1,num_heads:64,head_dim:128,distribution:[20,10,0,0],page_kv:64',
        'PagedMqaLogits,data_type:int8,batch_size:16,next_n:1,num_heads:32,head_dim:128,distribution:[4090,0,1,0,1,0,1,0,1,0,1,0,1,0,1,1]',
        'PagedMqaLogits,data_type:int8,batch_size:64,next_n:1,num_heads:64,head_dim:128,avg_context_len:8192,weights_dtype:bf16',
        'PagedMqaLogits,data_type:int8,batch_size:64,next_n:1,num_heads:64,head_dim:128,avg_context_len:8192',
    ]
    if is_ppu1v5_device():
        cases.append('PagedMqaLogits,data_type:fp4,batch_size:64,next_n:1,num_heads:64,head_dim:128,avg_context_len:8192')
        # Seven queries in one request cross the H8 six-query group boundary.
        cases.append('PagedMqaLogits,data_type:fp8,batch_size:8,next_n:1,num_heads:8,head_dim:64,'
                     'page_kv:128,is_varlen:1,varlen_indices:[0,0,0,0,0,0,0,1],'
                     'context_lens:[257,0,1,63,129,128,65,0],max_context_len:257')
        # Large-batch dumps replay an average rather than exact lengths.
        cases.append('PagedMqaLogits,data_type:fp8,batch_size:65,next_n:1,num_heads:8,head_dim:128,'
                     'page_kv:64,avg_context_len:4096,max_context_len:4096')
        for heads, head_dim in ((32, 64), (64, 128)):
            cases.append(f'PagedMqaLogits,data_type:fp8,batch_size:4,next_n:1,num_heads:{heads},'
                         f'head_dim:{head_dim},page_kv:32,context_pattern:[0,1,65,2049],max_context_len:2049')
    # Weighted varlen cases share the same runner. FP4 requires the last query in each run to be longest.
    varlen_cases = [(data_types[0], [0, 0, 1, 1], [129, 1, 0, 65])]
    if 'fp4' in data_types:
        varlen_cases.append(('fp4', [0, 0, 0, 0, 0, 1, 1, 2], [129, 0, 63, 128, 257, 1, 65, 0]))
    for dtype, ids, lengths in varlen_cases:
        for heads in (32, 64):
            cases.append(f'PagedMqaLogits,data_type:{dtype},batch_size:{len(ids)},next_n:1,num_heads:{heads},'
                         f'head_dim:128,page_kv:64,varlen_indices:{ids},context_lens:{lengths},'
                         f'max_context_len:{max(lengths)}')
    for case in cases:
        if is_ppu1v5_device() and 'data_type:int8' in case:
            continue
        set_acc_check(True)
        test_paged_mqa_logits(parse_deepgemm_string_re(case))
    # Large pages and non-power-of-two pages, with permuted physical pages.
    for data_type in data_types:
        for page_kv, num_heads in ((192, 32), (512, 64)):
            case = (f'PagedMqaLogits,data_type:{data_type},batch_size:7,next_n:1,'
                    f'num_heads:{num_heads},head_dim:128,page_kv:{page_kv},'
                    f'context_pattern:[0,1,63,{page_kv-1},{page_kv},{page_kv+1},{2*page_kv+1}],'
                    f'max_context_len:{3*page_kv}')
            set_acc_check(True)
            test_paged_mqa_logits(parse_deepgemm_string_re(case))
            if data_type == 'int8':
                test_paged_mqa_logits(parse_deepgemm_string_re(case + ',weights_dtype:bf16'))
    if is_ppu1v5_device():
        # Grouped FP8 at 128K: packed KV tails, five-query verification and uniform/mixed decode.
        set_acc_check(True)
        mixed_lengths = [0, 1, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
                         1023, 1024, 8191, 8192, 8193, 32767, 32768, 32769, 65535, 65536, 65537,
                         131071, 131072, 131073, 131927, 131928]
        for ids, length_key, lengths, max_len in (
            ([0, 0, 1, 1], 'context_lens', [131072, 131073, 65537, 0], 131073),
            ([i // 5 for i in range(20)], 'distribution', [131924] * 4, 131928),
            (list(range(32)), 'distribution', [131928] * 32, 131928),
            (list(range(32)), 'context_lens', mixed_lengths, 131928),
        ):
            case = (f'PagedMqaLogits,data_type:fp8,batch_size:{len(ids)},next_n:1,num_heads:32,head_dim:128,'
                    f'is_varlen:1,varlen_indices:{ids},{length_key}:{lengths},page_kv:64,'
                    f'max_context_len:{max_len},logits_dtype:fp32')
            # Match the standalone runner's seed without changing inputs for later cases.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.cuda.manual_seed(0)
                test_paged_mqa_logits(parse_deepgemm_string_re(case))
    else:
        # CUDA graph replay with changing context lengths.
        case = 'PagedMqaLogits,data_type:int8,batch_size:8,next_n:1,num_heads:32,head_dim:128,pre_distribution:[4090,0,1,0,1],distribution:[4090,0,1,0,1,100,200,300]'
        set_acc_check(False)
        test_paged_mqa_logits(parse_deepgemm_string_re(case))
    test_fp8_fp4_paged_mqa_moba_logits()
    test_fp8_paged_mqa_logits_grouped_graph_replay(8, 65)
    test_fp8_paged_mqa_logits_grouped_graph_replay(32, 32769)
    # H32 needs two waves of three grouped workers per CU to enable both schedules.
    switch_queries = max(256, 2 * 3 * deep_gemm.get_num_sms())
    test_fp8_paged_mqa_logits_grouped_graph_replay(32, 1024, num_queries=switch_queries, switch_schedule=True)
    test_fp8_paged_mqa_logits_grouped_graph_replay(32, 513, num_queries=4097)
    test_fp8_paged_mqa_logits_grouped_graph_replay(32, 640, num_queries=321)
    test_fp8_paged_mqa_logits_grouped_graph_replay(32, 65, num_queries=625, page_size=32)
    test_fp8_paged_mqa_logits_grouped_graph_replay(64, 32769)
    for capacity in (64, 768, 769):
        test_fp8_paged_mqa_logits_grouped_graph_replay(64, capacity, head_dim=64)
    test_fp8_paged_mqa_logits_grouped_graph_replay(64, 513, head_dim=64, num_queries=1025)
    print("Passed\n")


def replay_paged_mqa_moba_logits(args, *, check_accuracy=True, benchmark=False):
    """Replay one logged shape on signed unit keys, including cutoff ties."""
    rows, start = args['seq_len_q'], args['start_pos']
    pitch, select = args['page_stride'], args['topk']
    if args['data_type'] != torch.uint8 or select not in (0, 1):
        raise ValueError('expected MXFP4 keys and topk:0 or 1')
    offsets = args.get('cu_seqlens_q', [0, rows])
    starts = args.get('start_positions', [start])
    ragged = 'cu_seqlens_q' in args
    if (not starts or len(offsets) != len(starts) + 1 or offsets[0] != 0 or offsets[-1] != rows
            or (ragged and not select)):
        raise ValueError('invalid ragged TopK metadata')
    spans = [(lo, hi, pos) for lo, hi, pos in zip(offsets, offsets[1:], starts)]
    if (rows <= 0 or pitch < 2176 or pitch % 8
            or any(hi < lo or not 0 <= pos <= 10 * 2**20 - (hi - lo) for lo, hi, pos in spans)):
        raise ValueError('invalid query span or MXFP4 page stride')
    pages = max((pos + hi - lo + 63) // 64 for lo, hi, pos in spans if hi > lo)
    device = 'cuda'
    q = torch.ones((rows, 32, 256), device=device, dtype=torch.bfloat16)
    # The first two heads average to one, as do the remaining heads.
    q[:, 0].fill_(-1)
    q[:, 1].fill_(3)
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device=device)
    storage = torch.empty((pages, pitch), device=device, dtype=torch.uint8)
    cache = storage[:, :2176].view(pages, 16, 136)
    cache[..., 128:] = 127
    # Alternate the sign pattern by physical page to expose translation errors.
    cache[:, :8, :128] = 0xaa
    cache[:, 8:, :128] = 0x22
    cache[1::2, :, :128].bitwise_xor_(0x88)
    kwargs = dict(q=q, fused_kv_cache=cache, block_table=table, start_pos=start)
    op = deep_gemm.fp8_fp4_paged_mqa_moba_logits
    if select:
        op = deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk
        kwargs.update(tile_size=args['tile_size'], sorted=bool(args.get('sorted', 0)))
        if ragged:
            op = deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk_ragged
            table = torch.stack([table.roll(i) for i in range(len(starts))])
            kwargs.pop('start_pos')
            kwargs.update(block_table=table, cu_seqlens_q=offsets, start_positions=starts)

    def run():
        return op(**kwargs)

    if benchmark:
        from deep_gemm.testing import bench
        elapsed = bench(run)
        print(f" > Perf (rows={rows}, start={start}, topk={select}): {elapsed * 1e6:.2f} us")
    if not check_accuracy:
        return None if benchmark else run()
    pos = torch.cat([torch.arange(p, p + hi - lo, device=device, dtype=torch.int32) for lo, hi, p in spans])
    if select:
        ids, positions = run()
        assert ids.shape == (rows, 511) and ids.dtype == positions.dtype == torch.int32
        assert torch.equal(positions, pos)
    else:
        scores = run()
        width = (start + rows - 1) // 4
        assert scores.shape == (rows, width) and scores.dtype == torch.float32
        col = torch.arange(width, device=device)
        positive_key = (col % 16 >= 8) ^ (table[col // 16] % 2 != 0)
        values = torch.where(positive_key, 256., -256.)
    # Bound reference memory even for a very long recorded request.
    for b, (lo, hi, _) in enumerate(spans):
        if lo == hi:
            continue
        mapping = table[b] if ragged else table
        count = pos[lo:hi] // 4
        if select:
            block = ids[lo:hi].sort(1).values
            assert (block[:, 0] >= -1).all() and (block[:, -1] < count).all()
            assert ((block[:, 1:] > block[:, :-1]) | (block[:, 1:] == -1)).all()
            assert ((block >= 0).sum(1) == count.clamp_max(511)).all()
            tail = count % 16
            inverted = mapping[count // 16] % 2 != 0
            positive = (count // 16) * 8 + torch.where(inverted, tail.clamp_max(8), (tail - 8).clamp_min(0))
            chosen = (block % 16 >= 8) ^ (mapping[block.clamp_min(0) // 16] % 2 != 0)
            assert (((block >= 0) & chosen).sum(1) == positive.clamp_max(511)).all()
        else:
            for r in range(lo, hi, 64):
                end = min(r + 64, hi)
                expected = torch.where(col < pos[r:end, None] // 4, values, -torch.inf)
                assert torch.equal(scores[r:end], expected)


def test_fp8_fp4_paged_mqa_moba_logits():
    if is_ppu1v5_device():
        for rows in (1, 4, 5, 64):
            for topk in (0, 1):
                replay_paged_mqa_moba_logits(dict(data_type=torch.uint8, seq_len_q=rows, start_pos=64,
                                                   page_stride=2176, topk=topk, tile_size=0))


def test_fp8_paged_mqa_logits_grouped_graph_replay(
        num_heads, max_context_len, head_dim=128, num_queries=3, page_size=64, switch_schedule=False):
    if not is_ppu1v5_device():
        return
    q = torch.ones((num_queries, 1, num_heads, head_dim), device='cuda').to(torch.float8_e4m3fn)
    weights = (torch.arange(1, num_queries * num_heads + 1, device='cuda', dtype=torch.float32) % 193).view(num_queries, num_heads)
    keys = torch.zeros((4, page_size, 1, head_dim), device='cuda')
    keys[..., 0] = torch.tensor([448, 896, 1792, 3584], device='cuda').view(4, 1, 1)
    cache = kv_cache_cast_to_fp8(keys)
    indices = torch.tensor([0, 0, 1], device='cuda', dtype=torch.int32).repeat((num_queries + 2) // 3)[:num_queries]
    lengths = torch.ones((num_queries, 1), device='cuda', dtype=torch.int32)
    pages = (max_context_len + page_size - 1) // page_size
    table = (torch.arange(pages, device='cuda', dtype=torch.int32) % 2).expand(num_queries, -1).clone()
    table[2::3].add_(2)

    def make_metadata(ids):
        return deep_gemm.get_paged_mqa_logits_metadata(
            lengths, page_size, deep_gemm.get_num_sms(), indices=ids, metadata_extra=(1, num_heads, head_dim, q.dtype))

    # Callers own a fixed-size schedule buffer, sized from the matching plan.
    meta = torch.empty_like(make_metadata(indices))

    def run():
        fresh_meta = make_metadata(indices)
        assert fresh_meta.shape == meta.shape
        meta.copy_(fresh_meta)
        return deep_gemm.fp8_paged_mqa_logits(q, cache, weights, lengths, table, meta, max_context_len, indices=indices)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = run()

    # Regroup the second query. Singleton replay restores its original page mapping.
    grouped_ids = indices.clone()
    grouped_ids[1] = 1
    if switch_schedule:
        single_ids = torch.arange(num_queries, device='cuda', dtype=torch.int32)
        # The two plans share one boundary. The singleton suffix has the ungrouped schedule's size.
        grouped_workers = meta.size(0) - make_metadata(None).size(0)
        assert grouped_workers > 0

    for single in ((True, False, True) if switch_schedule else (False,)):
        if single:
            indices.copy_(single_ids)
            lengths.fill_(page_size + 1)
            table[1].copy_(table[0])
        else:
            indices.copy_(grouped_ids)
            lengths.copy_(lengths.new_tensor([0, 33, max_context_len]).repeat((num_queries + 2) // 3)[:num_queries, None])
            table[1].copy_(table[2])
        logits.fill_(float('nan'))
        graph.replay()
        expected = ref_paged_mqa_logits(q.float(), keys, weights, lengths, table, max_context_len)
        valid = torch.arange(max_context_len, device='cuda') < lengths
        torch.testing.assert_close(logits[valid], expected[valid], rtol=0, atol=0)
        if not single:
            assert torch.isnan(logits[::3]).all()
        if switch_schedule:
            idle = meta[:grouped_workers + 1] if single else meta[grouped_workers:]
            assert torch.equal(idle[1:], idle[:-1]), 'idle workers retained tasks from the previous replay'


def _run_mqa_avg_cases(prefill_cases, paged_cases):
    set_acc_check(True)
    for case in prefill_cases:
        print(case)
        test_mqa_logits(parse_deepgemm_string_re(case))
    for case in paged_cases:
        print(case)
        test_paged_mqa_logits(parse_deepgemm_string_re(case))


def test_unscaled_fp8_paged_avg(check_accuracy=True):
    if not is_ppu1v5_device():
        return
    fp8 = torch.float8_e4m3fn
    dim, n, width = 128, 4, 512
    sms = deep_gemm.get_num_sms()
    # Small integers keep dot products exact. Repage the same encoded K and scales.
    q = torch.randint(-4, 5, (2, n, 4, dim), device='cuda').float().to(fp8)
    k = torch.randint(-4, 5, (2, width, 1, dim), device='cuda').float().to(fp8)
    scales = torch.rand((2, width), device='cuda') + 0.5
    lens = torch.tensor([[16, 16, 16, 17], [510, 510, 511, 511]], device='cuda', dtype=torch.int32)
    if check_accuracy:
        valid = torch.arange(width, device='cuda') < lens.reshape(-1, 1)
        # Use one logical page per request as a common reference for all physical layouts.
        identity = torch.arange(2, device='cuda', dtype=torch.int32)[:, None]
        expected = {}
        for dtype in (torch.float32, torch.bfloat16):
            for sf in (None, scales):
                ref = ref_paged_mqa_logits(q.float(), k.float(), None, lens, identity, width, avg=True,
                                           avg_bf16_rounding=dtype == torch.bfloat16, avg_k_scales=sf)
                expected[dtype, sf is not None] = ref[valid].to(dtype)

    for page in (16, 32, 64, 128):
        order = torch.randperm(2 * width // page, device='cuda')
        table = order.argsort().to(torch.int32).view(2, -1)
        values = k.view(torch.uint8).view(-1, page * dim)[order]
        # Both the first page and the page stride are 4-byte aligned but not 16-byte aligned.
        plain = torch.nn.functional.pad(values, (4, 0))[:, 4:].view(fp8).view(-1, page, 1, dim)

        def pack(sf):
            packed = torch.cat((values, sf.view(-1, page)[order].view(torch.uint8)), dim=1)
            return packed.view(-1, page, 1, dim + 4)

        meta = deep_gemm.get_paged_mqa_logits_metadata(lens, page, sms, metadata_extra=(n, 4, dim, fp8))
        for cache, nonunit in ((plain, False), (pack(torch.ones_like(scales)), False), (pack(scales), True)):
            for dtype in (torch.float32, torch.bfloat16):
                logits = deep_gemm.fp8_paged_mqa_avg_logits(q, cache, lens, table, meta, width, logits_dtype=dtype)
                if check_accuracy:
                    torch.testing.assert_close(logits[valid], expected[dtype, nonunit], rtol=0, atol=0)

        if check_accuracy and page == 16:
            graph = torch.cuda.CUDAGraph()
            lengths = lens.clone()
            with torch.cuda.graph(graph):
                meta = deep_gemm.get_paged_mqa_logits_metadata(lengths, page, sms, metadata_extra=(n, 4, dim, fp8))
                logits = deep_gemm.fp8_paged_mqa_avg_logits(q, plain, lengths, table, meta, width,
                                                           logits_dtype=torch.float32)
            lengths.copy_(lengths.new_tensor([[63, 64, 64, 65], [0, 0, 1, 1]]))
            table.copy_(table.flip(1))
            logits.fill_(float('nan'))
            graph.replay()
            mask = torch.arange(width, device='cuda') < lengths.reshape(-1, 1)
            ref = ref_paged_mqa_logits(q.float(), plain.float(), None, lengths, table, width, avg=True)
            torch.testing.assert_close(logits[mask], ref[mask], rtol=0, atol=0)


def test_fp8_paged_avg_cache_contract():
    check = TestCase()
    fp8 = torch.float8_e4m3fn
    lens = torch.ones((1, 1), device='cuda', dtype=torch.int32)
    sms = deep_gemm.get_num_sms()
    # Page16 is unavailable for 810E INT8 and M890 weighted logits.
    if not is_ppu1v5_device():
        with check.assertRaisesRegex(RuntimeError, 'page_kv=16'):
            deep_gemm.get_paged_mqa_logits_metadata(lens, 16, sms, metadata_extra=(1, 4, 128, torch.int8))
        return
    with check.assertRaisesRegex(RuntimeError, 'page_kv=16'):
        deep_gemm.get_paged_mqa_logits_metadata(lens, 16, sms, metadata_extra=(1, 8, 128, fp8))
    with check.assertRaisesRegex(RuntimeError, 'page_kv=16'):
        deep_gemm.get_paged_mqa_logits_metadata(lens, 16, sms, indices=lens.new_zeros((1,)),
                                                metadata_extra=(1, 32, 128, torch.int8))

    table = torch.zeros_like(lens)
    q = torch.zeros((1, 1, 4, 128), device='cuda').to(fp8)
    plain = torch.zeros((1, 64, 1, 128), device='cuda').to(fp8)
    meta = deep_gemm.get_paged_mqa_logits_metadata(lens, 64, sms, metadata_extra=(1, 4, 128, fp8))
    with check.assertRaisesRegex(RuntimeError, r'kv_last_dim == head_dim \+ 4'):
        deep_gemm.fp8_paged_mqa_avg_logits(q, plain.view(torch.uint8), lens, table, meta, 64)
    with check.assertRaisesRegex(RuntimeError, 'unscaled E4M3'):
        deep_gemm.fp8_paged_mqa_avg_logits(q, plain.new_empty((1, 64, 1, 132)), lens, table, meta, 64)
    if torch.cuda.device_count() > 1:
        other = (q.device.index + 1) % torch.cuda.device_count()
        other_cache = torch.empty_like(plain, device=other)
        with check.assertRaisesRegex(RuntimeError, 'KV cache must be on the same device as q'):
            deep_gemm.fp8_paged_mqa_avg_logits(q, other_cache, lens, table, meta, 64)

    # Reusing valid metadata must not bypass the compute guards.
    weights = torch.ones((1, 8), device='cuda')
    q8 = q.new_empty((1, 1, 8, 128))
    meta8 = deep_gemm.get_paged_mqa_logits_metadata(lens, 64, sms, metadata_extra=(1, 8, 128, fp8))
    q4 = (torch.zeros((1, 1, 4, 64), device='cuda', dtype=torch.int8),
          torch.zeros((1, 1, 4), device='cuda', dtype=torch.int32))
    meta4 = deep_gemm.get_paged_mqa_logits_metadata(lens, 64, sms, metadata_extra=(1, 4, 128, torch.int8))
    # Use valid scaled layouts to isolate the page-size check from the E4M3 check.
    scaled8 = torch.empty((1, 16, 1, 128 + 4), device='cuda', dtype=torch.uint8)
    for cache8, message in ((scaled8, 'page_kv=16'), (plain, 'unscaled E4M3')):
        with check.assertRaisesRegex(RuntimeError, message):
            deep_gemm.fp8_paged_mqa_logits(q8, cache8, weights, lens, table, meta8, 64)
    with check.assertRaisesRegex(RuntimeError, 'unscaled E4M3'):
        deep_gemm.fp8_fp4_paged_mqa_avg_logits(q4, plain, lens, table, meta4, 64)

    case = _PagedFP4VarlenCase(heads=32, page=16, context=16, runs=[3])
    meta64 = deep_gemm.get_paged_mqa_logits_metadata(
        case.lengths, 64, sms, indices=case.ids, metadata_extra=(1, case.heads, 128, torch.int8))
    with check.assertRaisesRegex(RuntimeError, 'page_kv=16'):
        deep_gemm.fp8_fp4_paged_mqa_logits(
            case.q, case.cache, case.weights, case.lengths, case.table, meta64, case.context, indices=case.ids)


def test_mqa_avg_logits_loop():
    print('Testing Avg MQA Logits:')
    if not is_ppu1v5_device():
        prefill_cases = [
            f'MqaAvgLogits,data_type:int8,seq_len_q:{nq},seq_len_kv:{nk},'
            f'num_heads:{heads},head_dim:128,logits_dtype:bf16,compressed_logits:1'
            for heads, nq, nk in ((4, 129, 1025), (8, 4096, 8192))
        ]
        paged_cases = [
            f'PagedMqaAvgLogits,data_type:int8,batch_size:64,next_n:{next_n},'
            f'num_heads:{heads},head_dim:128,avg_context_len:2048,page_kv:{page},'
            f'max_context_len:4096,logits_dtype:bf16'
            for heads, next_n, page in (
                (4, 1, 64), (8, 2, 128), (8, 3, 192),
                (4, 4, 512), (4, 5, 64), (8, 6, 128),
            )
        ]
        _run_mqa_avg_cases(prefill_cases, paged_cases)
        print('Passed INT8 AVG H4/H8\n')
        return
    # Prefill covers all q_scale modes, both output dtypes, and an odd Q tail.
    prefill_cases = [
        'MqaAvgLogits,data_type:fp8,seq_len_q:129,seq_len_kv:1024,num_heads:4,head_dim:128,q_scale:0,logits_dtype:fp32,compressed_logits:1',
        'MqaAvgLogits,data_type:fp8,seq_len_q:256,seq_len_kv:1024,num_heads:4,head_dim:128,q_scale:1,logits_dtype:bf16,compressed_logits:1',
        'MqaAvgLogits,data_type:fp8,seq_len_q:256,seq_len_kv:1024,num_heads:4,head_dim:128,q_scale:2,logits_dtype:fp32,compressed_logits:1',
    ]
    # FP4 AVG requires compressed output. Keep Q/K tails, packed SFA
    # groups, and active/fallback balancing. On 39 CUs, Q4096/KV4096 uses
    # G=2 with multiple groups, covering their handoff for every Q-scale mode.
    prefill_cases += [
        f'MqaAvgLogits,data_type:fp4,seq_len_q:{seq_len_q},seq_len_kv:{seq_len_kv},'
        f'num_heads:4,head_dim:128,q_scale:{q_scale},logits_dtype:bf16,compressed_logits:1'
        for seq_len_q, seq_len_kv, q_scale in (
            (129, 258, 0), (129, 1025, 1), (129, 1025, 2), (1025, 2048, 0),
            (4096, 4096, 0), (4096, 4096, 1), (4096, 4096, 2),
        )
    ]
    # Eight heads: BF16, each scale mode, with partial Q and KV tiles.
    prefill_cases += [
        f'MqaAvgLogits,data_type:fp4,seq_len_q:{seq_len_q},seq_len_kv:{seq_len_kv},'
        f'num_heads:8,head_dim:128,q_scale:{q_scale},logits_dtype:{dtype},compressed_logits:1'
        for seq_len_q, seq_len_kv, q_scale, dtype in (
            (129, 258, 0, 'bf16'), (129, 1025, 1, 'bf16'), (129, 1025, 2, 'bf16'),
            (65, 1031, 0, 'bf16'), (257, 1025, 1, 'bf16'), (1025, 2049, 2, 'bf16'),
        )
    ]
    # Paged decode covers the four-head tile, empty contexts, and multiple next tokens.
    paged_cases = [
        'PagedMqaAvgLogits,data_type:fp8,batch_size:4,next_n:1,num_heads:4,head_dim:128,distribution:[0,1,127,1024],logits_dtype:bf16,page_kv:32',
        'PagedMqaAvgLogits,data_type:fp8,batch_size:8,next_n:2,num_heads:4,head_dim:128,avg_context_len:1024,logits_dtype:fp32',
        'PagedMqaAvgLogits,data_type:fp8,batch_size:8,next_n:5,num_heads:4,head_dim:128,avg_context_len:1024,logits_dtype:bf16,page_kv:128',
    ]
    # FP8 page16 covers both cache layouts, page boundaries and a partial final tile.
    for n, dim, dtype in ((1, 128, 'fp32'), (2, 64, 'fp32'), (3, 64, 'bf16'),
                          (4, 128, 'fp32'), (5, 128, 'bf16'), (6, 64, 'fp32')):
        for unscaled in (0, 1):
            paged_cases.append(
                f'PagedMqaAvgLogits,data_type:fp8,batch_size:12,next_n:{n},num_heads:4,head_dim:{dim},'
                f'logits_dtype:{dtype},page_kv:16,unscaled_kv:{unscaled},max_context_len:2064,'
                'context_pattern:[0,1,15,16,17,31,32,33,63,64,65,2049]')
    # MXFP4 page16 covers each page boundary within a 64-row tile and a partial final tile.
    for heads in (4, 8):
        for n in range(1, 7):
            paged_cases.append(
                f'PagedMqaAvgLogits,data_type:fp4,batch_size:15,next_n:{n},num_heads:{heads},head_dim:128,'
                'logits_dtype:bf16,page_kv:16,max_context_len:2064,'
                'context_pattern:[0,1,15,16,17,31,32,33,47,48,49,63,64,65,2049]')
    # FP4 BF16 cases cover both padded Q layouts, the original page sizes, request
    # switches, and the last request's partial Q/KV tiles.
    request_switch_batch = 32 * deep_gemm.get_num_sms() + 1
    paged_cases += [
        f'PagedMqaAvgLogits,data_type:fp4,batch_size:{request_switch_batch},next_n:1,num_heads:4,head_dim:128,context_pattern:[17],page_kv:32,max_context_len:128,logits_dtype:bf16',
        'PagedMqaAvgLogits,data_type:fp4,batch_size:7,next_n:4,num_heads:4,head_dim:128,distribution:[513,1,65,0,63,131,64],page_kv:64,max_context_len:1024,logits_dtype:bf16',
        f'PagedMqaAvgLogits,data_type:fp4,batch_size:{request_switch_batch},next_n:5,num_heads:4,head_dim:128,context_pattern:[17,0,1,63,64,65,129,257,513],page_kv:64,max_context_len:1024,logits_dtype:bf16',
        'PagedMqaAvgLogits,data_type:fp4,batch_size:1,next_n:6,num_heads:4,head_dim:128,distribution:[129],page_kv:128,max_context_len:256,logits_dtype:bf16',
    ]
    # Generalized pages: both Q layouts/output types, page and compute-tile tails.
    for data_type in ('fp4', 'fp8'):
        for next_n, page_kv, dtype in ((1, 192, 'fp32'), (4, 256, 'bf16'),
                                      (5, 512, 'bf16'), (6, 1024, 'fp32')):
            if data_type == 'fp4':
                dtype = 'bf16'
            paged_cases.append(
                f'PagedMqaAvgLogits,data_type:{data_type},batch_size:7,next_n:{next_n},'
                f'num_heads:4,head_dim:128,page_kv:{page_kv},logits_dtype:{dtype},'
                f'context_pattern:[0,1,63,{page_kv-1},{page_kv},{page_kv+1},{2*page_kv+1}],'
                f'max_context_len:{3*page_kv}')
    # H8 decode spans all next_n values and page32/64/512/non-power-of-two192.
    # Distinct request lengths exercise page boundaries and partial KV tiles.
    for next_n, page_kv, dtype in ((1, 32, 'bf16'), (2, 192, 'bf16'),
                                  (3, 512, 'bf16'), (4, 64, 'bf16'),
                                  (5, 512, 'bf16'), (6, 192, 'bf16')):
        paged_cases.append(
            f'PagedMqaAvgLogits,data_type:fp4,batch_size:7,next_n:{next_n},'
            f'num_heads:8,head_dim:128,page_kv:{page_kv},logits_dtype:{dtype},'
            f'context_pattern:[0,1,63,{page_kv-1},{page_kv},{page_kv+1},{2*page_kv+1}],'
            f'max_context_len:{3*page_kv}')
    for next_n, page_kv in ((1, 64), (6, 192)):
        paged_cases.append(
            f'PagedMqaAvgLogits,data_type:fp4,batch_size:{request_switch_batch},next_n:{next_n},'
            f'num_heads:8,head_dim:128,page_kv:{page_kv},logits_dtype:bf16,'
            f'context_pattern:[17,0,1,63,64,65,129,257,513],max_context_len:768')
    _run_mqa_avg_cases(prefill_cases, paged_cases)
    # Call directly: the shared AVG helper always enables compressed output.
    q = (torch.zeros((1, 4, 64), device='cuda', dtype=torch.int8),
         torch.zeros((1, 4), device='cuda', dtype=torch.int32))
    kv = (torch.zeros((1, 64), device='cuda', dtype=torch.int8),
          torch.zeros((1,), device='cuda', dtype=torch.int32))
    ks = torch.zeros((1,), device='cuda', dtype=torch.int32)
    ke = torch.ones((1,), device='cuda', dtype=torch.int32)
    try:
        deep_gemm.fp8_fp4_mqa_avg_logits(q, kv, ks, ke, max_seqlen_k=0)
    except RuntimeError as exc:
        assert 'AVG requires max_seqlen_k > 0' in str(exc), str(exc)
    else:
        raise AssertionError('AVG must reject max_seqlen_k=0')
    print("Passed\n")


def test_sparse_mqa_logits_loop():
    # Use the existing FP4 coverage for both sparse implementations.
    if get_arch_version() == 80:
        data_type = 'int8'
    elif is_ppu1v5_device():
        data_type = 'fp4'
    else:
        print('Skipping sparse MQA logits: requires PPU1.0 or PPU1.5')
        return
    print(f'Testing Sparse MQA Logits ({data_type}):')
    cases = [
        # Prefill: both block sizes, aligned/unaligned starts, odd Q tails, and empty selections.
        f'SparseMqaLogits,data_type:{data_type},seq_len_q:512,seq_len_kv:1024,num_heads:32,head_dim:128,sparse_block_kv:8,num_max_sparse_blocks:256,use_unaligned_ks:0,check_metadata:1',
        f'SparseMqaLogits,data_type:{data_type},seq_len_q:512,seq_len_kv:1024,num_heads:32,head_dim:128,sparse_block_kv:16,num_max_sparse_blocks:256,use_unaligned_ks:0,check_metadata:1',
        f'SparseMqaLogits,data_type:{data_type},seq_len_q:9,seq_len_kv:639,num_heads:32,head_dim:128,sparse_block_kv:8,num_max_sparse_blocks:128,use_unaligned_ks:1,check_metadata:1',
        f'SparseMqaLogits,data_type:{data_type},seq_len_q:9,seq_len_kv:639,num_heads:32,head_dim:128,sparse_block_kv:16,num_max_sparse_blocks:128,use_unaligned_ks:1,check_metadata:1',
        f'SparseMqaLogits,data_type:{data_type},seq_len_q:2,seq_len_kv:0,num_heads:32,head_dim:128,sparse_block_kv:16,num_max_sparse_blocks:4,use_unaligned_ks:0,check_metadata:1',
        # Paged decode: request boundaries, multi-entry schedules, and partial splits.
        f'PagedSparseMqaLogits,data_type:{data_type},seq_len_q:313,seq_len_kv:1023,num_heads:32,head_dim:128,sparse_block_kv:8,num_max_sparse_blocks:128,check_metadata:1',
        f'PagedSparseMqaLogits,data_type:{data_type},seq_len_q:512,seq_len_kv:65536,num_heads:32,head_dim:128,sparse_block_kv:16,num_max_sparse_blocks:128,check_metadata:1',
        f'PagedSparseMqaLogits,data_type:{data_type},seq_len_q:1,seq_len_kv:1025,num_heads:32,head_dim:128,sparse_block_kv:8,num_max_sparse_blocks:256,check_metadata:1',
        f'PagedSparseMqaLogits,data_type:{data_type},seq_len_q:2,seq_len_kv:0,num_heads:32,head_dim:128,sparse_block_kv:8,num_max_sparse_blocks:4,check_metadata:1',
        # Largest merge bucket with more schedule slots than metadata threads.
        f'SparseMqaLogits,data_type:{data_type},seq_len_q:9,seq_len_kv:65535,num_heads:32,head_dim:128,sparse_block_kv:8,num_max_sparse_blocks:4096,use_unaligned_ks:1,check_metadata:1',
        f'PagedSparseMqaLogits,data_type:{data_type},seq_len_q:9,seq_len_kv:65535,num_heads:32,head_dim:128,sparse_block_kv:16,num_max_sparse_blocks:4096,page_kv:128,check_metadata:1',
    ]
    set_acc_check(True)
    for case in cases:
        print(case)
        test_sparse_mqa_logits(parse_deepgemm_string_re(case))
    print("Passed\n")


def test_sparse_input_contracts(check_accuracy=True):
    """Page-table capacity and storage-offset alignment on both sparse layouts."""
    arch = get_arch_version()
    if arch not in (80, 89):
        print('Skipping sparse input contracts: requires PPU1.0 or PPU1.5')
        return
    is_int8 = arch == 80
    rows, page_kv, capacity, block_kv = 3, 128, 4, 8
    device = 'cuda'
    requests = torch.tensor([0, 0, 1], dtype=torch.int32, device=device)
    empty_lens = torch.zeros(rows, dtype=torch.int32, device=device)
    # No selected-block or page-table entry may be read for these empty windows.
    poison = torch.full((rows, capacity), 0x7fffffff, dtype=torch.int32, device=device)
    # Match the upstream sparse API: table capacity must be positive even for
    # all-empty contexts. Empty windows themselves remain supported.
    try:
        deep_gemm.get_paged_sparse_mqa_logits_metadata(
            empty_lens, torch.empty((rows, 0), dtype=torch.int32, device=device),
            requests, page_kv, poison, torch.int8, block_kv)
    except RuntimeError as error:
        assert 'max_pages > 0' in str(error), str(error)
    else:
        raise AssertionError('Zero-width sparse page table accepted')
    metadata = deep_gemm.get_paged_sparse_mqa_logits_metadata(
        empty_lens, torch.full((rows, 1), 0x7fffffff, dtype=torch.int32, device=device),
        requests, page_kv, poison, torch.int8, block_kv)
    if check_accuracy:
        decoded = decode_sparse_metadata(metadata, block_kv)
        assert decoded['num_kv_splits'] == 0 and decoded['splits'] == []
        # The scheduler retains one sentinel wave with no work.
        assert decoded['num_waves'] == 1
        assert all(entry == (0, 0, 0, 0) for entry in decoded['schedule'])

    def offset_view(tensor, byte_offset):
        assert byte_offset % tensor.element_size() == 0
        offset = byte_offset // tensor.element_size()
        storage = torch.empty(tensor.numel() + offset, dtype=tensor.dtype, device=device)
        view = storage[offset:].view(tensor.shape)
        view.copy_(tensor)
        assert view.is_contiguous() and view.storage_offset() == offset
        return view

    for paged in (False, True):
        width = 128 if is_int8 else 64
        qshape = (rows, 1, 32, width) if paged else (rows, 32, width)
        tensors = {
            'q': torch.full(qshape, 1 if is_int8 else 0x22, dtype=torch.int8, device=device),
            'weights': torch.full((rows, 32), 1 / 32, dtype=torch.bfloat16, device=device),
        }
        if not is_int8:
            tensors['q_scale'] = torch.full(qshape[:-1], 0x7f7f7f7f, dtype=torch.int32, device=device)
        k = torch.full((page_kv, width), 1 if is_int8 else 0x22, dtype=torch.int8, device=device)
        scales = torch.full((page_kv,), 1 if is_int8 else 0x7f7f7f7f,
                            dtype=torch.float32 if is_int8 else torch.int32, device=device)
        selected = torch.zeros((rows, capacity), dtype=torch.int32, device=device)
        lens = torch.full((rows,), block_kv, dtype=torch.int32, device=device)
        if paged:
            tensors['kv_cache'] = torch.cat((k.view(torch.uint8).flatten(),
                                             scales.view(torch.uint8).flatten())).view(1, page_kv, 1, width + 4)
            tensors['metadata'] = deep_gemm.get_paged_sparse_mqa_logits_metadata(
                lens, torch.zeros((rows, 1), dtype=torch.int32, device=device), requests,
                page_kv, selected, torch.int8, block_kv)
        else:
            tensors.update(k=k, k_scale=scales)
            tensors['metadata'] = deep_gemm.get_sparse_mqa_logits_metadata(
                empty_lens, lens, page_kv, selected, torch.int8, block_kv)

        def run(inputs):
            q = inputs['q'] if is_int8 else (inputs['q'], inputs['q_scale'])
            if paged:
                fn = deep_gemm.int8_paged_sparse_mqa_logits if is_int8 else deep_gemm.fp8_fp4_paged_sparse_mqa_logits
                kv = inputs['kv_cache']
            else:
                fn = deep_gemm.int8_sparse_mqa_logits if is_int8 else deep_gemm.fp8_fp4_sparse_mqa_logits
                kv = (inputs['k'], inputs['k_scale'])
            return fn(q, kv, inputs['weights'], inputs['metadata'], capacity, block_kv)

        # Nonzero offsets are legal when the resulting base address is aligned.
        aligned = {name: offset_view(tensor, 16) for name, tensor in tensors.items()}
        actual = run(aligned)
        if check_accuracy:
            torch.testing.assert_close(actual[:, :block_kv], torch.full_like(actual[:, :block_kv], 128), rtol=0, atol=0)
        names = {'q': 'q' if is_int8 else 'q[0]', 'q_scale': 'q[1]',
                 'k': 'kv_s[0]' if is_int8 else 'kv[0]',
                 'k_scale': 'kv_s[1]' if is_int8 else 'kv[1]'}
        for name, tensor in tensors.items():
            bad = offset_view(tensor, tensor.element_size())
            assert bad.data_ptr() % 16 != 0
            # A contiguous view retains its misaligned address after contiguous().
            assert bad.contiguous().data_ptr() == bad.data_ptr()
            try:
                run(dict(tensors, **{name: bad}))
            except RuntimeError as error:
                assert f'{names.get(name, name)} base address must be 16-byte aligned' in str(error), str(error)
            else:
                raise AssertionError(f'{name}: unaligned input accepted (paged={paged})')
        if not is_int8:
            # C4096/B16 gives S=65536; row 65536 would wrap to row zero.
            # The API must reject before allocating the >8 GiB output or
            # consuming metadata (the small fixture is deliberately reused).
            overflow_rows = 65537
            overflow_shape = (overflow_rows, 1, 32, 64) if paged else (overflow_rows, 32, 64)
            overflow_q = (
                torch.empty(overflow_shape, dtype=torch.int8, device=device),
                torch.empty(overflow_shape[:-1], dtype=torch.int32, device=device),
            )
            overflow_weights = torch.empty((overflow_rows, 32), dtype=torch.bfloat16, device=device)
            fn = deep_gemm.fp8_fp4_paged_sparse_mqa_logits if paged else deep_gemm.fp8_fp4_sparse_mqa_logits
            kv = tensors['kv_cache'] if paged else (tensors['k'], tensors['k_scale'])
            try:
                fn(overflow_q, kv, overflow_weights, tensors['metadata'], 4096, 16)
            except RuntimeError as error:
                assert 'Q * logits_stride <= 2^32' in str(error), str(error)
            else:
                raise AssertionError(f'FP4 overflowing output shape accepted (paged={paged})')
            del overflow_q, overflow_weights
    torch.cuda.synchronize()
    print('PASS: page-table capacity; empty windows; aligned offsets; unaligned inputs and FP4 overflow rejected')


def test_sparse_workspace():
    """Check sparse workspace lifetime across graph replay and larger eager calls.

    Packed FP4 inputs use an exact analytic logits reference. Metadata is also
    checked against the existing sparse schedule reference on two streams.
    """
    if not is_ppu1v5_device():
        print('Skipping sparse workspace: requires PPU1.5')
        return

    PAGE_KV = 128
    BLOCK_KV = 8
    TOPK_BLOCKS = 32
    NUM_PAGES = 32

    class PagedCase:
        def __init__(self, rows, phase=0):
            self.rows = rows
            self.q = (
                torch.full((rows, 1, 32, 64), 0x22, dtype=torch.int8, device="cuda"),
                torch.full((rows, 1, 32), 0x7F7F7F7F, dtype=torch.int32, device="cuda"),
            )
            self.weights = torch.full((rows, 32), 1 / 32, dtype=torch.bfloat16, device="cuda")
            # Fused page: all packed K payloads followed by all scale words.
            # E2M1 code 2 = 1, code 4 = 2; E8M0 byte 127 = scale 1.
            storage = torch.empty((NUM_PAGES, PAGE_KV * 68), dtype=torch.uint8, device="cuda")
            for page in range(NUM_PAGES):
                storage[page, : PAGE_KV * 64].fill_(0x22 if page % 2 == 0 else 0x44)
            storage[:, PAGE_KV * 64 :].fill_(0x7F)
            self.kv = storage.view(NUM_PAGES, PAGE_KV, 1, 68)
            self.lens = torch.empty(rows, dtype=torch.int32, device="cuda")
            self.table = torch.empty((rows, 9), dtype=torch.int32, device="cuda")
            self.blocks = torch.empty((rows, TOPK_BLOCKS), dtype=torch.int32, device="cuda")
            self.requests = torch.tensor([i // 3 for i in range(rows)], dtype=torch.int32, device="cuda")
            self.update(phase)

        def update(self, phase):
            boundaries = [127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025]
            lens = [boundaries[(i + phase) % len(boundaries)] for i in range(self.rows)]
            # Same request => identical table rows, including a pair crossing a page.
            tables = [[(j * 7 + (i // 3) * 3 + phase) % NUM_PAGES for j in range(9)]
                      for i in range(self.rows)]
            blocks, counts, expected, valid = [], [], [], []
            for length, table in zip(lens, tables):
                available = (length + BLOCK_KV - 1) // BLOCK_KV
                count = min(available, TOPK_BLOCKS)
                selected = list(range(count))
                if available > count:
                    selected[-1] = available - 1
                blocks.append(selected + [0] * (TOPK_BLOCKS - count))
                counts.append(count)
                row_expected, row_valid = [], []
                for slot in range(TOPK_BLOCKS):
                    block = blocks[-1][slot]
                    physical_page = table[block // (PAGE_KV // BLOCK_KV)]
                    for token in range(BLOCK_KV):
                        row_expected.append(128 * (1 + physical_page % 2))
                        row_valid.append(slot < count and block * BLOCK_KV + token < length)
                expected.append(row_expected)
                valid.append(row_valid)
            self.lens.copy_(torch.tensor(lens, dtype=torch.int32))
            self.table.copy_(torch.tensor(tables, dtype=torch.int32))
            self.blocks.copy_(torch.tensor(blocks, dtype=torch.int32))
            self.counts = counts
            self.expected = torch.tensor(expected, dtype=torch.bfloat16)
            self.valid = torch.tensor(valid, dtype=torch.bool)

        def run(self):
            metadata = deep_gemm.get_paged_sparse_mqa_logits_metadata(
                self.lens, self.table, self.requests, PAGE_KV,
                self.blocks, torch.int8, BLOCK_KV,
            )
            logits = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
                self.q, self.kv, self.weights, metadata, TOPK_BLOCKS, BLOCK_KV,
            )
            return metadata, logits

        def check(self, outputs):
            metadata, logits = outputs
            check_paged_sparse_metadata(metadata, self.blocks, self.counts, self.lens, self.table,
                                        self.requests, PAGE_KV, BLOCK_KV)
            actual = logits[:, : TOPK_BLOCKS * BLOCK_KV].cpu()
            torch.testing.assert_close(actual[self.valid], self.expected[self.valid], rtol=0, atol=0)


    def capture(case, stream):
        with torch.cuda.stream(stream):
            for _ in range(3):
                case.run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = case.run()
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        case.check(outputs)
        return graph, outputs

    print("device:", torch.cuda.get_device_name(), "DeepGemm:", deep_gemm.__file__, flush=True)
    torch.cuda.init()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(first):
        small_a = PagedCase(9)
    with torch.cuda.stream(second):
        small_b = PagedCase(13, phase=3)
    first.synchronize()
    second.synchronize()
    graph_a, output_a = capture(small_a, first)
    graph_b, output_b = capture(small_b, second)
    print("PASS: capture + exact logits/metadata reference on two streams", flush=True)

    # 2048 query rows exceed either captured case's old workspace allocation.
    # Release the eager intermediates and keep allocator churn alive through replay.
    with torch.cuda.stream(first):
        large = PagedCase(2048, phase=5)
        large_outputs = large.run()
    first.synchronize()
    large.check(large_outputs)
    del large_outputs, large
    torch.cuda.synchronize()
    churn = [torch.full((384 + rows * 8,), 0xA5, dtype=torch.uint8, device="cuda")
             for rows in (9, 13, 512, 2048)]
    torch.cuda.synchronize()
    print("PASS: 2048-row eager call after small captures", flush=True)

    for phase in range(20):
        with torch.cuda.stream(first):
            small_a.update(phase)
            graph_a.replay()
        with torch.cuda.stream(second):
            small_b.update(phase + 3)
            graph_b.replay()
        first.synchronize()
        second.synchronize()
        small_a.check(output_a)
        small_b.check(output_b)
    assert len(churn) == 4
    print("PASS: 40 replays, changing lengths/page mappings, exact metadata + logits", flush=True)

    cold_stream = torch.cuda.Stream()
    with torch.cuda.stream(cold_stream):
        cold_case = PagedCase(3)
    cold_stream.synchronize()
    try:
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=cold_stream):
            cold_case.run()
    except RuntimeError as error:
        assert "Warm up sparse MQA metadata" in str(error), str(error)
    else:
        raise AssertionError("First workspace allocation during capture must be rejected")
    graph_c, output_c = capture(cold_case, cold_stream)
    cold_case.check(output_c)
    print("PASS: cold capture rejected; warmup then capture/replay succeeds", flush=True)


def _full_cu_budget():
    return deep_gemm.get_num_sms() == torch.cuda.get_device_properties('cuda').multi_processor_count


# Request-grouped FP4 regressions: keep broad shape/performance sweeps offline.
def test_paged_fp4_varlen_metadata_scan():
    if not is_ppu1v5_device():
        return
    from bisect import bisect_right
    from itertools import groupby

    warp_size = torch.cuda.get_device_properties(torch.cuda.current_device()).warp_size

    def reference(ids, lengths, block_q, split_kv, workers, num_cus, tune_windows=False, paired_pages=False):
        starts, units, prefix, counts = [], [], [0], []
        pages_per_split = 2 if paired_pages else 1

        def setup(count):
            if block_q != 4:
                return 0
            return 192 if count == 1 and len(ids) > block_q * 6 * num_cus else 192 // pages_per_split

        streaming = bandwidth_bound = False
        if tune_windows:
            pages = sum(lengths[i * len(ids) // 32] // split_kv for i in range(32))
            streaming = pages * len(ids) >= 32 * (1 << 16)
            bandwidth_bound = pages * len(ids) >= 32 * (1 << 20)
        start = 0
        for _, run in groupby(ids):
            count = sum(1 for _ in run)
            end = start + count
            blocks = (count + block_q - 1) // block_q
            max_valid = (count + blocks - 1) // blocks
            pack = 2 if max_valid <= block_q // 2 else 1
            if count == 1 and len(ids) < warp_size * block_q:
                pack = block_q
            unit = count * pack * (2 if block_q == 4 and count == 1 else 1)
            if block_q == 4:
                base, remainder = divmod(count, blocks)
                remapped = (blocks - remainder if base == 3 else remainder if base == 2 else 0)
                if count < 3:
                    unit = (2 * (unit // pack + (blocks + 1) // 2) + remapped) * 5 * pack
                else:
                    unit = (12 * count + (9 if count == 3 else 0)) * pack
                if streaming:
                    unit = max(48, 13 * count) * pack if bandwidth_bound else max(36 * pack, unit)
            else:
                unit += ((count + 2 * block_q - 1) // (2 * block_q)) * pack
            width = split_kv * pack
            cost = ((lengths[end - 1] + width - 1) // width) * unit
            if cost:
                starts.append(start)
                counts.append(count)
                units.append(unit)
                prefix.append(prefix[-1] + cost + setup(count))
            start = end

        total = prefix[-1]
        starts.append(len(ids))
        boundaries = []
        for worker in range(workers + 1):
            if block_q == 4 and not bandwidth_bound:
                earlier_workers = workers - num_cus
                assigned = 64 * worker - 3 * max(0, worker - earlier_workers)
                target = total * assigned // (64 * workers - 3 * num_cus)
            else:
                target = total * worker // workers
            request = bisect_right(prefix, target) - 1
            split = 0
            if request < len(units):
                startup = setup(counts[request])
                left = max(0, target - prefix[request] - startup)
                right = prefix[request + 1] - target
                wave = workers * units[request]
                full_window = (paired_pages and workers != 6 * num_cus and counts[request] == 2 * block_q
                               and 2 * wave < total <= block_q * wave - wave // pages_per_split)
                margin = units[request] if full_window else units[request] // pages_per_split
                if min(left, right) <= min(margin, total // workers // 2):
                    request += int(right < left)
                else:
                    unit = units[request]
                    if block_q == 4:
                        rounded = left + unit // 2
                        tile_work = prefix[request + 1] - prefix[request] - startup
                        if rounded < tile_work:
                            left = rounded
                    split = left // unit
            q = starts[request]
            if paired_pages and request < len(counts):
                count = counts[request]
                split |= min(count, 255) << 24
                if len(ids) <= 65535 and count < 255:
                    q |= min(65535, lengths[q + count - 1]) << 16
            boundaries.append((q, split))
        return torch.tensor(boundaries, dtype=torch.int64).int()

    sms = deep_gemm.get_num_sms()
    full_grid = _full_cu_budget()
    for heads, block_q, split_kv, workers_per_cu, page in (
        (32, 4, 128, 5, 64), (32, 4, 128, 5, 128),
        (64, 2, 256, 3, 64), (64, 2, 256, 3, 128),
    ):
        query_counts = (255, 256, 257, 1023, 1024, 1025)
        if heads == 32 and page == 64 and full_grid:
            query_counts += (5, 32, 6 * sms, 6 * sms + 1, 65536)
        if heads == 32 and page == 128:
            query_counts += (31, 32, 33, 64, 127, 128, 129, 2048, 4096)
        for nq in query_counts:
            selected_workers = workers_per_cu
            if heads == 32 and page == 128 and full_grid and 32 <= nq <= 4096 and nq & (nq - 1) == 0:
                selected_workers = 6
            ids = torch.empty(nq, dtype=torch.int32, device='cuda')
            lengths = torch.empty((nq, 1), dtype=torch.int32, device='cuda')

            def update(phase):
                # Straddle warp/tile boundaries with live runs and interleave zero-work runs.
                stops = (1, 3, 9, 29, 34, 63, 97, 251, 265, 509, 522, 1019)
                cuts = [0] + [q + phase for q in stops if q + phase < nq] + [nq]
                windows = heads == 32 and page == 64 and nq == 32
                if windows:
                    cuts = range(0, nq + 1, 2 * block_q)
                host_ids, host_lengths = [], []
                for run, (start, end) in enumerate(zip(cuts, cuts[1:])):
                    count = end - start
                    last = 0 if phase == 2 or run % 4 == 1 else (17 + 5 * run + phase) * split_kv + 1
                    if heads == 32 and page == 64 and phase == 1 and last:
                        last += 1 << 16
                    if heads == 32 and page == 128 and phase == 1 and last:
                        # Switch the live-work estimate without recapturing the graph.
                        last += 1 << 20
                    if windows:
                        # Cross the short-window threshold without changing the graph.
                        last = (3 + phase) * selected_workers * sms // (len(cuts) - 1) * split_kv
                    host_ids.extend([3 * phase + run % 3] * count)
                    host_lengths.extend(max(0, last - offset) for offset in range(count - 1, -1, -1))
                ids.copy_(torch.tensor(host_ids, dtype=torch.int32))
                lengths.copy_(torch.tensor(host_lengths, dtype=torch.int32)[:, None])
                tune_windows = heads == 32 and page == 128 and full_grid and selected_workers == 5 and nq > 128
                paired = heads == 32 and page == 64 and full_grid
                expected = reference(host_ids, host_lengths, block_q, split_kv, sms * selected_workers, sms,
                                     tune_windows, paired)
                if paired:
                    starts = reference(host_ids, host_lengths, block_q, split_kv, 6 * sms, sms, paired_pages=True)[:-1]
                    packed = (starts[:, 0] & 0xffff) | (starts[:, 1] << 16)
                    packed[starts[:, 0] == nq] = -1
                    expected = torch.cat((expected, packed.view(-1, 2)))
                return expected

            def schedule():
                return deep_gemm.get_paged_mqa_logits_metadata(
                    lengths, page, sms, indices=ids, metadata_extra=(1, heads, 128, torch.int8))

            expected = update(0)
            assert torch.equal(schedule().cpu(), expected), (heads, nq, 'eager')
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                metadata = schedule()
            for phase in (1, 2):
                expected = update(phase)
                metadata.fill_(-1)
                graph.replay()
                assert torch.equal(metadata.cpu(), expected), (heads, nq, phase)
    print('PASS grouped FP4 metadata scan and Graph replay', flush=True)


class _PagedFP4VarlenCase:
    def __init__(self, heads, page, context=4097, runs=None):
        self.heads, self.page, self.context = heads, page, context
        # H32 splits the 12-query request into (4, 4) and (4, 0) reuse windows.
        self.runs = [1, 2, 3, 4, 5, 6, 9, 12] if runs is None else list(runs)
        self.nq = sum(self.runs)
        self.pages = (context + page - 1) // page
        self.ids = torch.empty(self.nq, device='cuda', dtype=torch.int32)
        self.lengths = torch.empty(self.nq, 1, device='cuda', dtype=torch.int32)
        self.table = torch.empty(self.nq, self.pages, device='cuda', dtype=torch.int32)
        q = torch.randn(self.nq, 1, heads, 128, device='cuda', dtype=torch.bfloat16)
        packed, sf = per_token_cast_to_fp4(q.view(-1, 128), use_ue8m0=True,
                                           gran_k=32, use_packed_ue8m0=True)
        self.q = (packed.view(self.nq, 1, heads, 64), sf.view(self.nq, 1, heads))
        self.q_ref = cast_back_from_fp4(packed, sf, gran_k=32,
                                        use_packed_ue8m0=True).view_as(q).to(torch.bfloat16)
        cache = torch.randn(len(self.runs) * self.pages, page, 1, 128,
                            device='cuda', dtype=torch.bfloat16)
        self.cache, self.cache_ref = kv_cache_cast_to_fp4(cache)
        self.weights = torch.randn(self.nq, heads, device='cuda', dtype=torch.bfloat16)
        self.update(0)

    def update(self, phase):
        runs = self.runs if phase % 2 == 0 else self.runs[::-1]
        ids, lengths, tables = [], [], []
        boundaries = [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, self.context]
        for r, count in enumerate(runs):
            ids.extend([7 if r % 2 == 0 else r + 20] * count)
            # Deliberately nonmonotonic, including zero-length rows.
            lengths.extend(min(self.context, boundaries[(r * 3 + t + phase) % len(boundaries)])
                           for t in range(count))
            lengths[-1] = max(lengths[-count:])
            row = [((r + phase) % len(runs)) * self.pages + p for p in range(self.pages)]
            tables.extend([row] * count)
        self.ids.copy_(torch.tensor(ids, device='cuda', dtype=torch.int32))
        self.lengths.copy_(torch.tensor(lengths, device='cuda', dtype=torch.int32)[:, None])
        self.table[:, :self.pages].copy_(torch.tensor(tables, device='cuda', dtype=torch.int32))

    def update_replay(self, phase):
        self.update(phase)
        if phase == 1:
            self.cache.flatten(1)[:len(self.cache_ref), self.page * 64:self.page * 68].add_(1)
            self.cache_ref.mul_(2)
            self.q[0].bitwise_xor_(-120)
            self.q[1].add_(0x01010101)
            self.q_ref.neg_().mul_(2)
            self.weights.mul_(0.5)
        elif phase == 2:
            self.lengths.zero_()

    def metadata(self):
        return deep_gemm.get_paged_mqa_logits_metadata(
            self.lengths, self.page, deep_gemm.get_num_sms(),
            indices=self.ids,
            metadata_extra=(1, self.heads, 128, torch.int8))

    def run(self):
        meta = self.metadata()
        output = deep_gemm.fp8_fp4_paged_mqa_logits(
            self.q, self.cache, self.weights, self.lengths, self.table, meta,
            self.context, indices=self.ids)
        return meta, output

    def check(self, output):
        valid = torch.arange(self.context, device='cuda')[None, :] < self.lengths
        expected = ref_paged_mqa_logits(self.q_ref, self.cache_ref, self.weights,
                                        self.lengths, self.table, self.context)
        diff = calc_diff(output.masked_fill(~valid, 0), expected.masked_fill(~valid, 0))
        assert diff < 1.5e-3, diff


def _check_paged_fp4_varlen_graph_replay():
    torch.manual_seed(34)
    for heads in (32, 64):
        for page in (32, 64, 128):
            case = _PagedFP4VarlenCase(heads, page)
            case.run()  # Warm up both kernels before capture.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                meta, output = case.run()
            sms = deep_gemm.get_num_sms()
            rows_per_cu = 5 if heads == 32 else 3
            if heads == 32 and page == 64 and _full_cu_budget():
                rows_per_cu = 8
            assert meta.shape == (rows_per_cu * sms + 1, 2)
            # Changing run boundaries, lengths and page mappings must affect replay.
            for phase in (0, 1):
                case.update(phase)
                output.fill_(float('nan'))
                graph.replay()
                case.check(output)
                valid = torch.arange(case.context, device='cuda')[None, :] < case.lengths
                assert torch.isnan(output[~valid]).all(), 'write beyond per-query context'
            if heads == 32 and page in (64, 128):
                # Like a serving runner, copy into a stable buffer before replay.
                stable_meta = meta.clone()
                external_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(external_graph):
                    external_output = deep_gemm.fp8_fp4_paged_mqa_logits(
                        case.q, case.cache, case.weights, case.lengths, case.table,
                        stable_meta, case.context, indices=case.ids)
                for phase in (0, 1):
                    case.update(phase)
                    stable_meta.copy_(case.metadata())
                    external_graph.replay()
                    case.check(external_output)

                # One run, all singletons and the zero-work schedule are distinct boundaries.
                for single in (True, False):
                    if single:
                        case.ids.fill_(7)
                        case.table.copy_(case.table[:1].expand_as(case.table).clone())
                        case.lengths[-1] = case.lengths.max()
                    else:
                        case.ids.copy_(torch.arange(case.nq, device='cuda', dtype=torch.int32))
                    graph.replay()
                    case.check(output)
                if page == 64:
                    case.lengths.fill_(case.context)
                    for span in (3, 4, 5):
                        case.ids.copy_(torch.arange(case.nq, device='cuda', dtype=torch.int32) // span)
                        output.fill_(float('nan'))
                        graph.replay()
                        case.check(output)
                case.lengths.zero_()
                output.fill_(float('nan'))
                graph.replay()
                assert torch.isnan(output).all(), 'zero context must not write logits'
            print('PASS grouped FP4 Graph replay', heads, page, flush=True)


def test_paged_fp4_varlen_replay():
    if not is_ppu1v5_device():
        return
    import os
    from pathlib import Path
    import subprocess
    import sys
    from unittest.mock import patch
    import utils

    _check_paged_fp4_varlen_graph_replay()
    set_acc_check(True)
    utils.set_benchmark(False)
    # One case covers exact nonmonotonic lengths, an empty request, Q>64 and tails.
    ids = [0] * 33 + [1] + [2] * 31
    lengths = [(q * 17) % 129 for q in range(65)]
    lengths[32] = max(lengths[:33])
    lengths[33] = 0
    lengths[-1] = max(lengths[34:])
    spec = (
        'PagedMqaLogits,data_type:fp4,batch_size:65,next_n:1,num_heads:32,'
        'head_dim:128,page_kv:64,max_context_len:16384,is_varlen:1,'
        f'varlen_indices:{ids},context_lens:{lengths}')
    cast = utils.kv_cache_cast_to_fp4
    seen = []
    def checked_cast(cache):
        # Two pages per nonempty request; never allocate one copy per query.
        assert cache.shape == (4, 64, 1, 128), cache.shape
        seen.append(True)
        return cast(cache)
    with patch.object(utils, 'kv_cache_cast_to_fp4', checked_cast):
        utils.test_paged_mqa_logits(parse_deepgemm_string_re(spec))
    assert seen
    env = os.environ.copy()
    env.pop('HGGC_WARM_UP', None)
    env['PPU_LIB_SHOW_PARAMS'] = '1'
    env['show_log'] = '1'
    # A short table at 65 * 192 entries switches grids when the pool
    # can back half of the table. Only four pages contain live data.
    command = [sys.executable, str(Path(__file__).with_name('run_deep_gemm.py')),
               '--format', spec + ',pool_pages:6240,block_table_cols:192', '--require_supported']
    dumped = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=180)
    assert dumped.returncode == 0 and 'Accuracy check passed' in dumped.stdout, dumped.stdout
    cases = [line.split('--format=', 1)[1] for line in dumped.stdout.splitlines()
             if line.startswith('[DeepGemm] --format=PagedMqaLogits,')]
    assert len(cases) == 1, dumped.stdout
    parsed = parse_deepgemm_string_re(cases[0])
    assert parsed['batch_size'] == 65 and parsed['next_n'] == 1 and parsed['is_varlen'] == 1
    assert parsed['varlen_indices'] == ids and parsed['context_lens'] == lengths
    assert parsed['distribution'] == [lengths[0], 0, lengths[34]]
    assert parsed['max_context_len'] == 16384
    assert parsed['pool_pages'] == 6240 and parsed['block_table_cols'] == 192
    command[3] = cases[0]
    replayed = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=180)
    assert replayed.returncode == 0 and 'Accuracy check passed' in replayed.stdout, replayed.stdout
    assert '[DeepGemm] --format=' + cases[0] in replayed.stdout.splitlines(), replayed.stdout
    # This table must cover two rotations of the five-CTA grid before
    # changing the pool size can switch between the two schedules.
    sms = deep_gemm.get_num_sms()
    if _full_cu_budget() and 65 * 192 >= 2 * (5 * sms) * 4 * 8:
        command[3] = cases[0].replace('pool_pages:6240', 'pool_pages:6239')
        smaller = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, timeout=180, check=True)
        for log in (dumped.stdout, replayed.stdout):
            assert 'kNumQStages:1,' in log and f'threadblock_count:{6 * sms},' in log, log
        assert 'Accuracy check passed' in smaller.stdout, smaller.stdout
        assert 'kNumQStages:2,' in smaller.stdout and f'threadblock_count:{5 * sms},' in smaller.stdout, smaller.stdout
    print('PASS grouped FP4 allocation and dump/replay', flush=True)


def _check_sparse_merge_paths(capacity):
    # Unequal prefixes, empty rows, gapped, interleaved and disjoint IDs.
    # Pad the larger case past Q128 to exercise shared-memory staging.
    block, page, full = 8, 128, 2 * capacity
    sizes = [13, full, full, 17, 0, 1, 0, 0, full, full, 33, 32, 15, 0,
             full, full, full, full, 17, 17, full, full, full, full,
             1, 1, 14, 14, 16, 16]  # Identical runs ending before or on a split boundary.
    rows = 129 if capacity == 4096 else len(sizes) + 1
    sizes += [0] * (rows - len(sizes) - 1) + [17]
    counts = [min(n, capacity) for n in sizes]
    lengths = torch.tensor(sizes, device='cuda', dtype=torch.int32) * block
    indices = torch.arange(capacity, device='cuda', dtype=torch.int32).repeat(rows, 1)
    indices[1, 13:] *= 2
    indices[2, 17:] *= 2
    indices[8:10] *= 2
    indices[9, 1:-1] += 1
    indices[14:16] *= 2
    indices[15] += 1
    indices[16] += capacity
    # Aligned and unaligned starts in a reversed page table.
    indices[20:22] += page // block
    indices[22:24] += 3
    indices[indices.new_tensor(counts)[:, None] <= torch.arange(capacity, device='cuda')] = -1
    pool = full * block
    starts = torch.zeros_like(lengths)
    ids = torch.arange(rows, device='cuda', dtype=torch.int32) // 2
    table = torch.arange(pool // page, device='cuda', dtype=torch.int32).flip(0).repeat(rows, 1)

    metadata = deep_gemm.get_sparse_mqa_logits_metadata(starts, lengths, pool, indices, torch.int8, block)
    ref = ref_sparse_metadata(indices, counts, starts, lengths, pool, block, capacity, False)
    verify_sparse_metadata(decode_sparse_metadata(metadata, block), ref, rows)
    metadata = deep_gemm.get_paged_sparse_mqa_logits_metadata(lengths, table, ids, page, indices, torch.int8, block)
    check_paged_sparse_metadata(metadata, indices, counts, lengths, table, ids, page, block)


def test_sparse_fp4_paged():
    """Check both pipeline depths, mixed gathers and graph replay with a padded page stride."""
    if not is_ppu1v5_device():
        return
    for capacity in (2048, 4096):
        _check_sparse_merge_paths(capacity)

    cases = [(32, 4, 2049), (256, 32, 32769)]
    cases += [(rows, rows // 8, 1025) for rows in (64, 128, 512, 1024, 2048, 4096)]
    plans = [(p, *case, 2048) for p in (64, 128) for case in cases]
    # Odd MTP runs, partial bundles, compact gathers and more groups than scratch.
    plans += [(128, 520, 65, 8193, 512), (128, 552, 69, 16385, 1024)]
    plans += [(128, n, run, 16385, 256) for n, run in
              ((127, 4), (128, 4), (132, 6), (133, 3), (135, 5), (2052, 4), (129, 5))]
    plans += [(page, 2049, 4, 129, 2048) for page in (64, 128)]
    plans.append((64, 2047, 23, 2049, 512))
    plans.append((128, 132, 4, 129, 2048))
    # Independent rows across request boundaries, with one unpaired query.
    plans.append((128, 2 * 7 * deep_gemm.get_num_sms() + 1, 3, 32768, 2048))
    plans.append((128, 1024, 128, 32768, 2048))
    _check_sparse_fp4_plans(plans)

    # Exercise an even reduced grid, including one unpaired query.
    sms = deep_gemm.get_num_sms()
    try:
        deep_gemm.set_num_sms(max(1, (sms - 1) // 2 * 2))
        wave = 2 * 7 * deep_gemm.get_num_sms()
        _check_sparse_fp4_plans([(128, n, 1, 4096, 256) for n in (wave, wave + 1)])
        # Replay both paired merges and independent gathers with a padded KV page.
        _check_sparse_fp4_plans([(128, wave, 4, 8192, 512)], page_padding=128)
    finally:
        deep_gemm.set_num_sms(sms)


def _check_sparse_fp4_plans(plans, page_padding=0):
    block = 8
    for page, rows, group, context, capacity in plans:
        runs = [min(group, rows - start) for start in range(0, rows, group)]
        case = _PagedFP4VarlenCase(32, page, context, runs)
        lengths = case.lengths.flatten()
        case.table = torch.nn.functional.pad(case.table, (0, 5))[:, :case.pages]
        stride = (page * 68 + 511) // 512 * 512 + page_padding
        storage = case.cache.new_full((len(case.cache), stride), 0xAC)
        case.cache = storage.as_strided(case.cache.shape, (stride, 68, 68, 1)).copy_(case.cache)
        indices = lengths.new_zeros((rows, capacity))

        def run():
            meta = deep_gemm.get_paged_sparse_mqa_logits_metadata(
                lengths, case.table, case.ids, page, indices, torch.int8, block)
            return meta, deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
                case.q, case.cache, case.weights, meta, capacity, block)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            lengths.zero_()
            run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            meta, output = run()
        scattered = page == 128 and context >= 2 * capacity * block
        phases = (0, 1, 2)
        if page_padding:
            phases = (0, 6, 7, 8, 6, 4, 2)
        elif scattered:
            phases = (0, 1, 3, 4, 5, 2) if group >= 4 else (0, 1, 3, 2)
        for phase in phases:
            case.update_replay(phase)
            new, counts = make_sparse_kv_block_indices(
                lengths, torch.zeros_like(lengths), block, capacity, seed=42, request_indices=case.ids.tolist())
            indices.copy_(new)
            if phase == 0 and scattered:
                # Replay a dense prefix and then scattered IDs with the same page-table width.
                indices.copy_(torch.arange(capacity, device='cuda', dtype=indices.dtype))
            if phase == 1 and scattered:
                # The first split is contiguous. Later splits gather disjoint blocks.
                n = rows if capacity == 256 else 16
                lengths[:n] = context
                counts[:n] = [capacity] * n
                indices[:n] = torch.arange(capacity, device='cuda')
                indices[:n, 16:] *= 2
                if capacity != 256:
                    indices[1:n:2, 16:] += 1
                elif rows == 135:
                    lengths[10:12] = 0
                    counts[10:12] = [0, 0]
            if phase == 3:
                # Nearly identical scattered sets with shared IDs shifted by one slot.
                lengths.fill_(context)
                counts[:] = [capacity] * rows
                indices[:] = 2 * torch.arange(capacity, device='cuda') + 1
                indices[1::2, 0] = 0
                indices[1::2, 1:] -= 2
            if phase in (4, 5, 6, 7, 8):
                # One list per request, one per pair, or disjoint lists for adjacent rows.
                lengths.fill_(context)
                counts[:] = [capacity] * rows
                owners = case.ids if phase == 4 else torch.arange(rows, device='cuda')
                if phase == 5:
                    owners //= 2
                indices[:] = 2 * torch.arange(capacity, device='cuda') + (owners[:, None] & 1)
                if phase == 7:
                    # Keep the scattered tail while shortening the first request.
                    short = capacity // 4
                    lengths[:group] = short * block
                    counts[:group] = [short] * group
                    indices[:group, :short] = torch.arange(short, device='cuda')
                elif phase == 8:
                    # The same lists no longer share requests across rows.
                    case.ids.copy_(owners)
            if phase == 2:
                indices.fill_(2**31 - 1)
            output.fill_(float('nan'))
            graph.replay()
            if page_padding and phase in (4, 6, 7, 8):
                assert case.cache.stride(0) == page * 68 + page_padding
                independent = meta.view(torch.int32)[0].item() == -1
                assert independent == (phase == 6)
            check_paged_sparse_metadata(meta, indices, counts, lengths, case.table, case.ids, page, block)
            written = torch.arange(capacity * block, device='cuda') < lengths.new_tensor(counts)[:, None] * block
            assert torch.isnan(output[~written]).all()
            if phase == 2:
                continue
            width = min(capacity, (context + block - 1) // block) * block
            pos = (indices.long()[:, :, None] * block + torch.arange(block, device='cuda')).flatten(1)[:, :width]
            valid = written[:, :width] & (pos < lengths[:, None])
            expected = torch.empty_like(pos, dtype=torch.float32)
            for first in range(0, rows, 8):
                batch = slice(first, first + 8)
                physical = case.table[batch].gather(1, pos[batch] // page)
                keys = case.cache_ref[physical, pos[batch] % page, 0]
                expected[batch] = ref_sparse_mqa_logits(case.q_ref[batch, 0], keys, case.weights[batch], valid[batch])
            actual = output[:, :width].float().masked_fill(~valid, 0)
            error = (actual - expected).norm() / expected.norm().clamp_min(1e-30)
            assert error <= 0.01, (rows, phase, error)


def test_fp4_tuned_decode_rows():
    """Replay grouped decode through a bounded external metadata buffer."""
    if not is_ppu1v5_device() or not _full_cu_budget():
        return
    sms = deep_gemm.get_num_sms()
    # Match the capacity reserved by vLLM-SAIL. Only hand the active slice to compute.
    buffer = torch.empty((8 * sms + 1, 2), device='cuda', dtype=torch.int32)
    mixed = [1, 2, 3, 4, 5, 6, 7, 4]
    cases = [(64, [4] * n) for n in (2, 3, 33, 128)]
    cases += [(64, runs) for runs in ([1], [1, 1], [3], [4], [1] * 4, [5])]
    cases += [(64, [4] * (q // 4) + ([q % 4] if q % 4 else [])) for q in (6 * sms, 6 * sms + 1)]
    cases += [(64, [1] * (6 * sms + 1)), (64, [5] * 48)]
    # Eight pages per row fit one rotation only after the grid is full.
    boundary = 6 * sms * 4
    cases += [(64, [4] * (6 * sms) + tail) for tail in ([], [1])]
    cases += [(64, [254, 255, 256]), (64, mixed), (64, [5, 6, 7, 8, 9])]
    cases += [(128, mixed * n) for n in (1, 2, 4, 8, 16, 32, 64, 128)]
    cases += [(128, runs) for runs in ([1] * 256, [5] * 8, [6] * 8, [1, 2, 3, 4, 5] * 6,
                                       [3, 3, 5, 6, 7] * 8, [31, 32, 33, 64, 96],
                                       mixed * 8 + [3], mixed * 32 + [1])]
    cases = [(page, runs, 16384 if page == 64 else 1025) for page, runs in cases]
    # Odd page tails, both within a single run and across request boundaries.
    long_context = 64 * (6 * sms * 4 * 8 + 1) - 1
    cases.extend((64, runs, long_context) for runs in ([3], [1, 2, 1], [5], [6, 6]))
    # Cover both the folded tail and register reuse in one mixed request batch.
    cases.extend((64, [5, 6, 7, 8, 9] * 8, length) for length in (4096, 16384))
    for page, runs, context in cases:
        at_boundary = page == 64 and sum(runs) in (boundary, boundary + 1)
        case = _PagedFP4VarlenCase(32, page, context=8 * page if at_boundary else context, runs=runs)
        rows = case.nq
        width = max(case.pages, 132096 // page) if page == 64 else (8196 if rows in (90, 1024) else case.pages)
        if at_boundary:
            width = case.pages
        elif page == 64 and rows > 6 * sms and runs[0] in (1, 5):
            # Keep the logical table narrow even when the pool has spare pages.
            width = case.pages
            pool = case.cache.new_empty((rows * width, *case.cache.shape[1:]))
            pool[:len(case.cache)].copy_(case.cache)
            case.cache = pool
        case.table = torch.zeros(rows, width, device='cuda', dtype=torch.int32)
        case.update(0)
        if rows in (40, 192, 259, 1025):
            # Reserve the prefetch threshold. Only live pages need initialization.
            pool = case.cache.new_empty((32 * 1024, *case.cache.shape[1:]))
            pool[:case.cache.size(0)].copy_(case.cache)
            case.cache = pool
            del pool
        backing = case.weights.new_empty(case.weights.numel() + 1)
        case.weights = backing[1:].view_as(case.weights).copy_(case.weights)
        assert case.weights.data_ptr() % 4 == 2
        workers = 6 if page == 128 and rows & (rows - 1) == 0 else 5
        if page == 64:
            workers = 6 if rows <= 4 else 8
        active = buffer[:workers * sms + 1]
        capacity = width * page if page == 64 else case.context

        def score(meta):
            return deep_gemm.fp8_fp4_paged_mqa_logits(
                case.q, case.cache, case.weights, case.lengths, case.table, meta, capacity, indices=case.ids)

        def run():
            # Keep metadata alive through logits allocation to protect the NaN canary.
            metadata = case.metadata()
            assert metadata.shape == active.shape
            return score(active.copy_(metadata))

        run()
        if (page == 128 and rows == 32) or (page == 64 and rows == 5):
            try:
                score(buffer[:(5 if page == 128 else 6) * sms + 1])
            except RuntimeError as exc:
                assert 'grouped MXFP4 metadata' in str(exc)
            else:
                raise AssertionError('accepted stale grouped metadata')
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        for phase in (0, 1, 2):
            case.update_replay(phase)
            if page == 64 and phase != 2:
                case.lengths.fill_(case.context if phase else min(8192, case.context))
            buffer.fill_(-1)
            output.fill_(float('nan'))
            graph.replay()
            assert (buffer[len(active):] == -1).all()
            if phase != 2:
                case.check(output[:, :case.context])
            valid = torch.arange(capacity, device='cuda')[None, :] < case.lengths
            assert torch.isnan(output[~valid]).all()
        print('PASS grouped FP4 bounded replay', page, rows, flush=True)


def test_nvtx():
    print('Testing nvtx dump:')
    import torch.cuda.nvtx as nvtx
    data_type = 'fp8' if is_ppu1v5_device() else 'int8'
    nvtx.range_push("paged_mqa_logits")
    for batch_size in (1, 64):
        for num_heads in (32, 64):
            case = f'PagedMqaLogits,data_type:{data_type},batch_size:{batch_size},next_n:1,avg_context_len:8192,num_heads:{num_heads},head_dim:128'
            set_acc_check(False)
            test_paged_mqa_logits(parse_deepgemm_string_re(case))
    nvtx.range_pop()
    print("Passed\n")


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    random.seed(0)

    # test_nvtx()

    test_ks_ke()
    test_per_layer_cache_view()
    test_paged_int8_page_boundaries()
    test_mqa_logits_loop()
    test_mqa_compressed_boundaries()
    test_fp4_mqa_compressed_boundaries()
    test_fp4_mqa_packed_replay()
    test_paged_mqa_metadata_scan()
    test_paged_mqa_logits_loop()
    test_unscaled_fp8_paged_avg()
    test_fp8_paged_avg_cache_contract()
    test_mqa_avg_logits_loop()
    test_sparse_mqa_logits_loop()
    test_sparse_fp4_paged()
    test_sparse_input_contracts()
    test_sparse_workspace()
    test_fp4_tuned_decode_rows()
    test_paged_fp4_varlen_metadata_scan()
    test_paged_fp4_varlen_replay()
