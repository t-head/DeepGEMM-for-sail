import random
import torch

import deep_gemm
from utils import test_mqa_logits, test_paged_mqa_logits, test_sparse_mqa_logits, set_acc_check, parse_deepgemm_string_re
from utils import is_ppu1v5_device, get_arch_version
from utils import per_token_cast_to_fp4, cast_back_from_fp4, kv_cache_cast_to_fp4, ref_paged_mqa_logits, calc_diff
from utils import kv_cache_cast_to_fp8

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
    for label, starts, ends in (('short', base_starts, base_ends), ('wide', wide_starts, wide_ends)):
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


def _check_paged_metadata_scan():
    # Exercise the legacy two-column scan, not the request-grouped FP4 path.
    # These fixed configurations use split64 (FP8/INT8 DSA) and split256 (FP4 AVG).
    configs = [(1, 64, torch.float8_e4m3fn if is_ppu1v5_device() else torch.int8, 64)]
    if is_ppu1v5_device():
        configs.append((3, 4, torch.int8, 256))
    for next_n, heads, dtype, split in configs:
        # Partial warp, full scan, full scan + cross-warp tail, and carried sum.
        for batch in (33, 1024, 1057, 2081):
            row = torch.arange(batch, dtype=torch.int64)
            lengths = torch.empty((batch, next_n), dtype=torch.int32, device='cuda')
            for phase in range(6):
                last = ((row * 37 + phase * 13) % 129) * split + (row + phase) % 3 - 1
                last.clamp_(min=0)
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
    if not is_ppu1v5_device():
        # CUDA graph replay with changing context lengths.
        case = 'PagedMqaLogits,data_type:int8,batch_size:8,next_n:1,num_heads:32,head_dim:128,pre_distribution:[4090,0,1,0,1],distribution:[4090,0,1,0,1,100,200,300]'
        set_acc_check(False)
        test_paged_mqa_logits(parse_deepgemm_string_re(case))
    test_fp8_paged_mqa_logits_h8_graph_replay()
    print("Passed\n")


def test_fp8_paged_mqa_logits_h8_graph_replay():
    if not is_ppu1v5_device():
        return
    page_size, max_context_len = 64, 65
    q = torch.ones((3, 1, 8, 128), device='cuda').to(torch.float8_e4m3fn)
    weights = torch.arange(1, 25, device='cuda', dtype=torch.float32).view(3, 8)
    keys = torch.zeros((4, page_size, 1, 128), device='cuda')
    keys[..., 0] = torch.tensor([448, 896, 1792, 3584], device='cuda').view(4, 1, 1)
    cache = kv_cache_cast_to_fp8(keys)
    indices = torch.tensor([0, 0, 1], device='cuda', dtype=torch.int32)
    lengths = torch.ones((3, 1), device='cuda', dtype=torch.int32)
    table = torch.tensor([[0, 1], [0, 1], [2, 3]], device='cuda', dtype=torch.int32)

    def run():
        meta = deep_gemm.get_paged_mqa_logits_metadata(
            lengths, page_size, deep_gemm.get_num_sms(), indices=indices, metadata_extra=(1, 8, 128, q.dtype))
        return deep_gemm.fp8_paged_mqa_logits(q, cache, weights, lengths, table, meta, max_context_len, indices=indices)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = run()
    # Move the middle query to the other request and extend the last query across a page boundary.
    indices[1] = 1
    table[1].copy_(table[2])
    lengths.copy_(lengths.new_tensor([[0], [33], [65]]))
    logits.fill_(float('nan'))
    graph.replay()
    expected = ref_paged_mqa_logits(q.float(), keys, weights, lengths, table, max_context_len)
    valid = torch.arange(max_context_len, device='cuda') < lengths
    torch.testing.assert_close(logits[valid], expected[valid], rtol=0, atol=0)
    assert torch.isnan(logits[0]).all()


def _run_mqa_avg_cases(prefill_cases, paged_cases):
    set_acc_check(True)
    for case in prefill_cases:
        print(case)
        test_mqa_logits(parse_deepgemm_string_re(case))
    for case in paged_cases:
        print(case)
        test_paged_mqa_logits(parse_deepgemm_string_re(case))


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
    from utils import decode_sparse_metadata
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
    from utils import decode_sparse_metadata, ref_paged_sparse_metadata, verify_paged_sparse_metadata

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
            ref = ref_paged_sparse_metadata(
                self.blocks, self.counts, self.lens, self.table, self.requests,
                PAGE_KV, BLOCK_KV, TOPK_BLOCKS,
            )
            verify_paged_sparse_metadata(
                decode_sparse_metadata(metadata, BLOCK_KV), ref, self.rows, self.requests,
            )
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


def test_fp4_sparse_q4():
    """Verify Q4 sparse FP4 metadata, Cap4096, bitwise parity, graph replay, and page-bound assert."""
    if not is_ppu1v5_device():
        print('Skipping FP4 sparse Q4: requires PPU1.5')
        return
    torch.manual_seed(0)
    import subprocess
    import sys

    def verify_q4_metadata(metadata, sparse_indices, counts, sparse_block_kv, is_paged,
                           page_kv=0, block_table=None, request_ids=None):
        num_slots = deep_gemm.get_num_sms() * 6
        bps = 128 // sparse_block_kv
        half_b = bps // 2
        half_ok = (not is_paged) or (page_kv >= 64)
        bpp = (page_kv // sparse_block_kv) if is_paged else 1
        words = metadata.view(torch.int32).cpu().tolist()
        num_splits, num_waves, unaligned = words[0], words[1], words[2]
        assert unaligned == 0 and num_waves >= 1
        split_words = 4 + bps * 2
        got_splits, base_ranges, base_nq = [], {}, {}
        for s in range(num_splits):
            off = 4 + s * split_words
            w0, w1, w2, w3 = (words[off + i] & 0xFFFFFFFF for i in range(4))
            qb, nq = w0 & 0x0FFFFFFF, w0 >> 28
            assert 1 <= nq <= 4
            nb = w1 & 0x1FFFFFFF
            flags = (bool(w1 & 0x80000000), bool(w1 & 0x40000000), bool(w1 & 0x20000000))
            sbases = (w2 & 0xFFFF, w2 >> 16, w3 & 0xFFFF, w3 >> 16)
            blks = []
            for bi in range(bps):
                phys = words[off + 4 + bi * 2] & 0xFFFFFFFF
                po = words[off + 5 + bi * 2] & 0xFFFFFFFF
                blks.append((phys, (po & 0xFF, (po >> 8) & 0xFF, (po >> 16) & 0xFF, po >> 24)))
            got_splits.append((qb, nq, nb, flags, sbases, blks))
            if qb not in base_ranges:
                base_ranges[qb] = [s, s + 1]
                base_nq[qb] = nq
            else:
                assert base_ranges[qb][1] == s and base_nq[qb] == nq
                base_ranges[qb][1] = s + 1

        # Build canonical Q4 reference splits.
        idx_cpu = sparse_indices.cpu().tolist()
        bt_cpu = block_table.cpu().tolist() if is_paged else None
        req_cpu = request_ids.cpu().tolist() if is_paged else None
        total_q = len(counts)
        groups = []
        if is_paged:
            i = 0
            while i < total_q:
                j = i + 1
                while j < total_q and req_cpu[j] == req_cpu[i]:
                    j += 1
                for g in range(i, j, 4):
                    groups.append((g, min(4, j - g)))
                i = j
        else:
            groups = [(g, min(4, total_q - g)) for g in range(0, total_q, 4)]

        def is_contig(lo, hi, cnt):
            return hi == lo + cnt - 1 and (not is_paged or (lo // bpp) == (hi // bpp))

        ref_splits = []
        for qb, nq in groups:
            rows = [idx_cpu[qb + k][:counts[qb + k]] if k < nq else [] for k in range(4)]
            pos = [0, 0, 0, 0]
            merged = []
            while any(pos[k] < len(rows[k]) for k in range(4)):
                v = min(rows[k][pos[k]] for k in range(4) if pos[k] < len(rows[k]))
                present = tuple(pos[k] < len(rows[k]) and rows[k][pos[k]] == v for k in range(4))
                merged.append((v, tuple(pos), present))
                for k in range(4):
                    pos[k] += int(present[k])
            for sp in range(0, len(merged), bps):
                chunk = merged[sp:sp + bps]
                nb = len(chunk)
                cf = (nb == bps) and is_contig(chunk[0][0], chunk[-1][0], nb)
                h0 = half_ok and not cf and nb >= half_b and is_contig(chunk[0][0], chunk[half_b - 1][0], half_b)
                h1 = half_ok and not cf and nb == bps and is_contig(chunk[half_b][0], chunk[-1][0], half_b)
                sbases = chunk[0][1]
                blks = []
                for log_id, p4, pres in chunk:
                    phys = (bt_cpu[qb][log_id // bpp] * bpp + (log_id % bpp)) if is_paged else (log_id * sparse_block_kv)
                    offs = tuple((p4[k] - sbases[k]) if pres[k] else 0xFF for k in range(4))
                    blks.append((phys, offs))
                blks += [(0, (0xFF, 0xFF, 0xFF, 0xFF))] * (bps - nb)
                ref_splits.append((qb, nq, nb, (cf, h0, h1), sbases, blks))

        assert len(got_splits) == len(ref_splits), (len(got_splits), len(ref_splits))
        sort_key = lambda x: (x[0], tuple(b[0] for b in x[5]), x[2])
        got_sorted = sorted(got_splits, key=sort_key)
        ref_sorted = sorted(ref_splits, key=sort_key)
        for g, r in zip(got_sorted, ref_sorted):
            assert g[:4] == r[:4] and g[5] == r[5], (g[:5], r[:5])
            for k in range(4):
                if any(b[1][k] != 0xFF for b in r[5]):
                    assert g[4][k] == r[4][k], (k, g[4], r[4])

        # Validate schedule tiling across all 6*SMs slots.
        sched_off = 4 + num_splits * split_words
        covered = []
        for e in range(num_waves * num_slots):
            b, en, qb, nq = words[sched_off + e * 4:sched_off + (e + 1) * 4]
            if b == 0 and en == 0:
                continue
            lo, hi = base_ranges[qb]
            assert lo <= b < en <= hi and nq == base_nq[qb], (b, en, qb, nq)
            covered.append((b, en))
        covered.sort()
        cur = 0
        for b, en in covered:
            assert b == cur and en > b
            cur = en
        assert cur == num_splits

    # 1. Paged Q4 (page64/sbk16 + CUDA Graph replay with changing inputs, plus page128/sbk8).
    for page_kv, block_kv, do_graph in ((64, 16, True), (128, 8, False)):
        rows, topk, num_pages = 512, 512, 64
        bpp = page_kv // block_kv
        avail_blocks = 640
        max_pages = (avail_blocks + bpp - 1) // bpp
        q_raw = torch.randn(rows, 32, 128, device='cuda', dtype=torch.bfloat16)
        qp, qs = per_token_cast_to_fp4(q_raw.view(-1, 128), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        q_in = (qp.view(rows, 1, 32, 64), qs.view(rows, 1, 32))
        weights = torch.randn(rows, 32, device='cuda', dtype=torch.bfloat16)
        kv_raw = torch.randn(num_pages, page_kv, 1, 128, device='cuda', dtype=torch.bfloat16)
        kv_cache, _ = kv_cache_cast_to_fp4(kv_raw)
        lens_t = torch.empty(rows, dtype=torch.int32, device='cuda')
        table_t = torch.empty((rows, max_pages), dtype=torch.int32, device='cuda')
        blocks_t = torch.empty((rows, topk), dtype=torch.int32, device='cuda')
        req_t = torch.empty(rows, dtype=torch.int32, device='cuda')

        def fill_paged(phase):
            # Mix request run sizes 1..6, empty rows, single-pair bypass, full/half-contig, and 2-stage merge.
            req_list, lens_list, tables, blks, counts = [], [], [], [], []
            r, idx = 0, 0
            run_pat = (4, 3, 2, 1, 6, 5, 4, 4)
            while idx < rows:
                sz = min(run_pat[(r + phase) % len(run_pat)], rows - idx)
                tbl = [((r * 5 + p * 3 + phase) % num_pages) for p in range(max_pages)]
                for local in range(sz):
                    req_list.append(r)
                    tables.append(tbl)
                    mode = (r + phase) % 5
                    if (mode == 0 and local >= 2) or (mode == 1 and local < 2):
                        c, ln, sel = 0, 0, []  # Trigger single-pair bypass (n2+n3==0 or n0+n1==0).
                    elif mode == 2:
                        c, ln, sel = topk, topk * block_kv, list(range(topk))  # Contiguous fast path.
                    elif mode == 3:
                        # Non-contiguous topk from avail_blocks > topk, preserving half/full-page runs.
                        drop = set(range(bpp + (local % 4), avail_blocks, 7))
                        sel = [b for b in range(avail_blocks) if b not in drop][:topk]
                        c, ln = topk, avail_blocks * block_kv
                    else:
                        c = min(topk, 16 + local * 9)
                        ln, sel = c * block_kv - (local % block_kv), list(range(c))
                    counts.append(c)
                    lens_list.append(ln)
                    blks.append(sel + [0] * (topk - c))
                idx += sz
                r += 1
            req_t.copy_(torch.tensor(req_list, dtype=torch.int32))
            lens_t.copy_(torch.tensor(lens_list, dtype=torch.int32))
            table_t.copy_(torch.tensor(tables, dtype=torch.int32))
            blocks_t.copy_(torch.tensor(blks, dtype=torch.int32))
            return counts, lens_list

        def run_paged():
            meta = deep_gemm.get_paged_sparse_mqa_logits_metadata(
                lens_t, table_t, req_t, page_kv, blocks_t, torch.int8, block_kv)
            out = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
                q_in, kv_cache, weights, meta, topk, block_kv)
            return meta, out

        def check_paged(meta, out, counts, lens_list):
            verify_q4_metadata(meta, blocks_t, counts, block_kv, True, page_kv, table_t, req_t)
            page_bytes = kv_cache.view(num_pages, -1)
            p_fp = page_bytes[:, :page_kv * 64].view(num_pages, page_kv, 64)
            p_sf = page_bytes[:, page_kv * 64:].view(torch.int32).view(num_pages, page_kv)
            for qi in (0, 1, 2, 3, 4, 7, 10, 15, 24, 63, 255, 511):
                c = counts[qi]
                if c == 0:
                    continue
                npages = (lens_list[qi] + page_kv - 1) // page_kv
                pages = table_t[qi, :npages].long()
                k_fp = p_fp[pages].reshape(-1, 64).view(torch.int8)
                k_sf = p_sf[pages].reshape(-1)
                ref_full = deep_gemm.fp8_fp4_mqa_logits(
                    (q_in[0][qi:qi + 1, 0], q_in[1][qi:qi + 1, 0]),
                    (k_fp, k_sf), weights[qi:qi + 1],
                    torch.zeros(1, device='cuda', dtype=torch.int32),
                    torch.tensor([lens_list[qi]], device='cuda', dtype=torch.int32),
                    max_seqlen_k=int(k_fp.size(0)))
                sel_toks = (blocks_t[qi, :c].long()[:, None] * block_kv +
                            torch.arange(block_kv, device='cuda')).reshape(-1)
                valid_tok = sel_toks < lens_list[qi]
                torch.testing.assert_close(
                    out[qi, :c * block_kv][valid_tok], ref_full[0, sel_toks[valid_tok]], rtol=0, atol=0)

        counts, lens_list = fill_paged(0)
        if do_graph:
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for _ in range(2):
                    meta, out = run_paged()
            stream.synchronize()
            check_paged(meta, out, counts, lens_list)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                g_meta, g_out = run_paged()
            for phase in (1, 2, 3):
                with torch.cuda.stream(stream):
                    counts, lens_list = fill_paged(phase)
                    g_out.fill_(float('nan'))
                    g.replay()
                stream.synchronize()
                check_paged(g_meta, g_out, counts, lens_list)
        else:
            for _ in range(2):
                meta, out = run_paged()
            torch.cuda.synchronize()
            check_paged(meta, out, counts, lens_list)

    # 2. Contiguous (non-paged) Q4 with odd Q tail (259 % 4 == 3) and both block sizes.
    for block_kv, rows, nk in ((16, 259, 12288), (8, 257, 6144)):
        topk = 512
        q_raw = torch.randn(rows, 32, 128, device='cuda', dtype=torch.bfloat16)
        k_raw = torch.randn(nk, 128, device='cuda', dtype=torch.bfloat16)
        qp, qs = per_token_cast_to_fp4(q_raw.view(-1, 128), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        kp, ksf = per_token_cast_to_fp4(k_raw, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        q_in = (qp.view(rows, 32, 64), qs.view(rows, 32))
        kv_in = (kp, ksf.view(nk))
        weights = torch.randn(rows, 32, device='cuda', dtype=torch.bfloat16)
        ks_list, ke_list, blks, counts = [], [], [], []
        nblocks = nk // block_kv
        for i in range(rows):
            if i % 19 == 0:
                ks_list.append(0); ke_list.append(0); counts.append(0); blks.append([0] * topk)
            elif i < 64:
                ks_list.append(0); ke_list.append(topk * block_kv); counts.append(topk)
                blks.append(list(range(topk)))
            elif i < 128:
                c = 32 + (i % 13) * 7
                ks_b = (i // 16) * 8
                ks_list.append(ks_b * block_kv); ke_list.append((ks_b + c) * block_kv - (i % block_kv))
                counts.append(c); blks.append(list(range(ks_b, ks_b + c)) + [0] * (topk - c))
            else:
                ks_b = ((i // 32) * 8) % (nblocks - topk - 64)
                drop = set(range(ks_b + (i % 4), nblocks, 11))
                sel = [b for b in range(ks_b, nblocks) if b not in drop][:topk]
                ks_list.append(ks_b * block_kv); ke_list.append(nk)
                counts.append(topk); blks.append(sel)
        ks_t = torch.tensor(ks_list, dtype=torch.int32, device='cuda')
        ke_t = torch.tensor(ke_list, dtype=torch.int32, device='cuda')
        blocks_t = torch.tensor(blks, dtype=torch.int32, device='cuda')
        meta = deep_gemm.get_sparse_mqa_logits_metadata(ks_t, ke_t, nk, blocks_t, torch.int8, block_kv)
        verify_q4_metadata(meta, blocks_t, counts, block_kv, False)
        out = deep_gemm.fp8_fp4_sparse_mqa_logits(q_in, kv_in, weights, meta, topk, block_kv)
        ref_dense = deep_gemm.fp8_fp4_mqa_logits(q_in, kv_in, weights, ks_t, ke_t, max_seqlen_k=nk)
        for qi in (0, 1, 2, 3, 19, 63, 64, 65, 128, rows - 3, rows - 2, rows - 1):
            c = counts[qi]
            if c == 0:
                continue
            toks = (blocks_t[qi, :c].long()[:, None] * block_kv +
                    torch.arange(block_kv, device='cuda')).reshape(-1)
            valid_tok = toks < ke_list[qi]
            rel = toks[valid_tok] - ks_list[qi]
            torch.testing.assert_close(out[qi, :c * block_kv][valid_tok], ref_dense[qi, rel], rtol=0, atol=0)

    # 3. Cap4096 Q4 execution (1024 threads, 160 KiB dynamic SMEM) on contiguous and paged paths.
    topk4k, block_kv4k = 4096, 16
    nk4k = (topk4k + 4) * block_kv4k
    base_ids = torch.arange(topk4k, dtype=torch.int32, device='cuda')
    rows_c = 256
    q_raw = torch.randn(rows_c, 32, 128, device='cuda', dtype=torch.bfloat16)
    k_raw = torch.randn(nk4k, 128, device='cuda', dtype=torch.bfloat16)
    qp, qs = per_token_cast_to_fp4(q_raw.view(-1, 128), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    kp, ksf = per_token_cast_to_fp4(k_raw, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    q_in = (qp.view(rows_c, 32, 64), qs.view(rows_c, 32))
    kv_in = (kp, ksf.view(nk4k))
    weights = torch.randn(rows_c, 32, device='cuda', dtype=torch.bfloat16)
    ks_t = torch.zeros(rows_c, dtype=torch.int32, device='cuda')
    ke_t = torch.full((rows_c,), nk4k, dtype=torch.int32, device='cuda')
    blks4k = base_ids.unsqueeze(0).expand(rows_c, topk4k).clone()
    drops = (torch.arange(128, rows_c, dtype=torch.int32, device='cuda') % 4 + 1).unsqueeze(1)
    blks4k[128:] = torch.where(base_ids.unsqueeze(0) >= drops, base_ids.unsqueeze(0) + 1, base_ids.unsqueeze(0))
    meta = deep_gemm.get_sparse_mqa_logits_metadata(ks_t, ke_t, nk4k, blks4k, torch.int8, block_kv4k)
    hdr = meta[:16].view(torch.int32).cpu().tolist()
    assert hdr[0] > 0 and hdr[1] >= 1 and hdr[2] == 0, hdr
    out = deep_gemm.fp8_fp4_sparse_mqa_logits(q_in, kv_in, weights, meta, topk4k, block_kv4k)
    sub_q = torch.tensor([0, 3, 127, 128, 129, 130, 131, 255], device='cuda')
    ref = deep_gemm.fp8_fp4_mqa_logits(
        (q_in[0][sub_q], q_in[1][sub_q]), kv_in, weights[sub_q], ks_t[sub_q], ke_t[sub_q], max_seqlen_k=nk4k)
    for idx_i, qi in enumerate(sub_q.tolist()):
        toks = (blks4k[qi].long()[:, None] * block_kv4k + torch.arange(block_kv4k, device='cuda')).reshape(-1)
        torch.testing.assert_close(out[qi], ref[idx_i, toks], rtol=0, atol=0)

    rows_p, page_kv4k = 512, 64
    num_pages4k = (nk4k + page_kv4k - 1) // page_kv4k
    q_raw = torch.randn(rows_p, 32, 128, device='cuda', dtype=torch.bfloat16)
    qp, qs = per_token_cast_to_fp4(q_raw.view(-1, 128), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    q_in_p = (qp.view(rows_p, 1, 32, 64), qs.view(rows_p, 1, 32))
    weights_p = torch.randn(rows_p, 32, device='cuda', dtype=torch.bfloat16)
    kv_raw_p = torch.randn(num_pages4k, page_kv4k, 1, 128, device='cuda', dtype=torch.bfloat16)
    kv_cache_p, _ = kv_cache_cast_to_fp4(kv_raw_p)
    bt_p = torch.arange(num_pages4k, dtype=torch.int32, device='cuda').unsqueeze(0).expand(rows_p, num_pages4k).contiguous()
    req_p = torch.arange(rows_p, dtype=torch.int32, device='cuda') // 4
    lens_p = torch.full((rows_p,), nk4k, dtype=torch.int32, device='cuda')
    blks4k_p = base_ids.unsqueeze(0).expand(rows_p, topk4k).clone()
    drops_p = (torch.arange(256, rows_p, dtype=torch.int32, device='cuda') % 4 + 1).unsqueeze(1)
    blks4k_p[256:] = torch.where(base_ids.unsqueeze(0) >= drops_p, base_ids.unsqueeze(0) + 1, base_ids.unsqueeze(0))
    meta_p = deep_gemm.get_paged_sparse_mqa_logits_metadata(lens_p, bt_p, req_p, page_kv4k, blks4k_p, torch.int8, block_kv4k)
    hdr_p = meta_p[:16].view(torch.int32).cpu().tolist()
    assert hdr_p[0] > 0 and hdr_p[1] >= 1 and hdr_p[2] == 0, hdr_p
    out_p = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(q_in_p, kv_cache_p, weights_p, meta_p, topk4k, block_kv4k)
    p_flat = kv_cache_p.view(num_pages4k, -1)
    log_fp = p_flat[:, :page_kv4k * 64].reshape(-1, 64).view(torch.int8)
    log_sf = p_flat[:, page_kv4k * 64:].reshape(-1).view(torch.int32)
    sub_p = torch.tensor([0, 3, 255, 256, 257, 258, 259, 511], device='cuda')
    ref_p = deep_gemm.fp8_fp4_mqa_logits(
        (q_in_p[0][sub_p].view(-1, 32, 64), q_in_p[1][sub_p].view(-1, 32)),
        (log_fp, log_sf), weights_p[sub_p],
        torch.zeros(len(sub_p), dtype=torch.int32, device='cuda'),
        torch.full((len(sub_p),), int(log_fp.size(0)), dtype=torch.int32, device='cuda'),
        max_seqlen_k=int(log_fp.size(0)))
    for idx_i, qi in enumerate(sub_p.tolist()):
        toks = (blks4k_p[qi].long()[:, None] * block_kv4k + torch.arange(block_kv4k, device='cuda')).reshape(-1)
        torch.testing.assert_close(out_p[qi], ref_p[idx_i, toks], rtol=0, atol=0)

    # 4. Isolated-subprocess regression: invalid page candidate must trigger Q4 device assert.
    for contig_bad in (True, False):
        code = (
            "import sys, torch; sys.path[:] = sys.argv[1:]; import deep_gemm\n"
            "rows, topk, page_kv, block_kv, width = 512, 512, 64, 16, 4\n"
            "lens = torch.full((rows,), 32, dtype=torch.int32, device='cuda')\n"
            "table = torch.zeros((rows, width), dtype=torch.int32, device='cuda')\n"
            "req = torch.arange(rows, dtype=torch.int32, device='cuda') // 4\n"
            "blocks = torch.zeros((rows, topk), dtype=torch.int32, device='cuda')\n"
            + ("blocks[:, 0] = 16; blocks[:, 1] = 17\n" if contig_bad
               else "blocks[:, 0] = 0; blocks[:, 1] = 16\n")
            + "print('BEFORE_Q4_INVALID_LAUNCH', flush=True)\n"
              "deep_gemm.get_paged_sparse_mqa_logits_metadata("
              "lens, table, req, page_kv, blocks, torch.int8, block_kv)\n"
              "torch.cuda.synchronize()\n"
              "print('UNEXPECTED_Q4_SUCCESS', flush=True)\n"
        )
        res = subprocess.run([sys.executable, '-c', code, *sys.path], text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        assert res.returncode != 0 and 'BEFORE_Q4_INVALID_LAUNCH' in res.stdout, (
            f'Invalid Q4 worker did not reach kernel launch (contig={contig_bad}, rc={res.returncode}): {res.stdout}')
        assert 'UNEXPECTED_Q4_SUCCESS' not in res.stdout, (
            f'Invalid Q4 page candidate succeeded (contig={contig_bad}): {res.stdout}')
        assert any(marker in res.stdout for marker in (
            'device-side assert', 'logical_page_idx', 'HGGC_SUCCESS', 'Assertion error', 'CUDA error',
        )), f'Invalid Q4 worker failed without expected device-error signature (contig={contig_bad}, rc={res.returncode}): {res.stdout}'
    print('PASS: FP4 sparse Q4 paged/contiguous metadata, Cap4096, bitwise parity, Graph replay, and page-bound assert')


# Request-grouped FP4 regressions: keep broad shape/performance sweeps offline.
def test_paged_fp4_varlen_metadata_scan():
    if not is_ppu1v5_device():
        return
    from bisect import bisect_right
    from itertools import groupby

    def reference(ids, lengths, block_q, split_kv, workers, num_cus):
        starts, units, prefix = [], [], [0]
        startup = 192 if block_q == 4 else 0
        start = 0
        for _, run in groupby(ids):
            count = sum(1 for _ in run)
            end = start + count
            blocks = (count + block_q - 1) // block_q
            max_valid = (count + blocks - 1) // blocks
            span = 1 << (max_valid - 1).bit_length()
            pack = block_q // span
            unit = count * pack * (2 if pack == 4 else 1)
            if block_q == 4:
                base, remainder = divmod(count, blocks)
                remapped = (blocks - remainder if base == 3 else remainder if base == 2 else 0)
                if count < 3:
                    unit = (2 * (unit // pack + (blocks + 1) // 2) + remapped) * 5 * pack
                else:
                    unit = (12 * count + (9 if count == 3 else 0)) * pack
            else:
                unit += ((count + 2 * block_q - 1) // (2 * block_q)) * pack
            width = split_kv * pack
            cost = ((lengths[end - 1] + width - 1) // width) * unit
            if cost:
                starts.append(start)
                units.append(unit)
                prefix.append(prefix[-1] + cost + startup)
            start = end

        total = prefix[-1]
        starts.append(len(ids))
        boundaries = []
        for worker in range(workers + 1):
            if block_q == 4:
                earlier_workers = workers - num_cus
                assigned = 64 * worker - 3 * max(0, worker - earlier_workers)
                target = total * assigned // (64 * workers - 3 * num_cus)
            else:
                target = total * worker // workers
            request = bisect_right(prefix, target) - 1
            split = 0
            if request < len(units):
                left = max(0, target - prefix[request] - startup)
                right = prefix[request + 1] - target
                if min(left, right) <= min(units[request], total // workers // 2):
                    request += int(right < left)
                else:
                    unit = units[request]
                    if block_q == 4:
                        rounded = left + unit // 2
                        tile_work = prefix[request + 1] - prefix[request] - startup
                        if rounded < tile_work:
                            left = rounded
                    split = left // unit
            boundaries.append((starts[request], split))
        return torch.tensor(boundaries, dtype=torch.int32)

    sms = deep_gemm.get_num_sms()
    for heads, block_q, split_kv, workers_per_cu in ((32, 4, 128, 5), (64, 2, 256, 3)):
        for nq in (255, 256, 257, 1023, 1024, 1025):
            ids = torch.empty(nq, dtype=torch.int32, device='cuda')
            lengths = torch.empty((nq, 1), dtype=torch.int32, device='cuda')

            def update(phase):
                # Straddle warp/tile boundaries with live runs and interleave zero-work runs.
                stops = (1, 29, 34, 63, 97, 251, 265, 509, 522, 1019)
                cuts = [0] + [q + phase for q in stops if q + phase < nq] + [nq]
                host_ids, host_lengths = [], []
                for run, (start, end) in enumerate(zip(cuts, cuts[1:])):
                    count = end - start
                    last = 0 if phase == 2 or run % 4 == 1 else (17 + 5 * run + phase) * split_kv + 1
                    host_ids.extend([3 * phase + run % 3] * count)
                    host_lengths.extend(max(0, last - offset) for offset in range(count - 1, -1, -1))
                ids.copy_(torch.tensor(host_ids, dtype=torch.int32))
                lengths.copy_(torch.tensor(host_lengths, dtype=torch.int32)[:, None])
                return reference(host_ids, host_lengths, block_q, split_kv, sms * workers_per_cu, sms)

            def schedule():
                return deep_gemm.get_paged_mqa_logits_metadata(
                    lengths, 64, sms, indices=ids, metadata_extra=(1, heads, 128, torch.int8))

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
    def __init__(self, heads, page, context=4097):
        self.heads, self.page, self.context = heads, page, context
        # H32 splits the 12-query request into (4, 4) and (4, 0) reuse windows.
        self.runs = [1, 2, 3, 4, 5, 6, 9, 12]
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
        self.table.copy_(torch.tensor(tables, device='cuda', dtype=torch.int32))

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
        assert not torch.isnan(diff) and diff < 1.5e-3, diff


def _check_paged_fp4_varlen_graph_replay():
    torch.manual_seed(34)
    for heads in (32, 64):
        for page in (32, 64, 128):
            case = _PagedFP4VarlenCase(heads, page)
            case.run()  # Warm up both kernels before capture.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                meta, output = case.run()
            workers_per_cu = 5 if heads == 32 else 3
            assert meta.shape == (workers_per_cu * deep_gemm.get_num_sms() + 1, 2)
            # Changing run boundaries, lengths and page mappings must affect replay.
            for phase in (0, 1):
                case.update(phase)
                output.fill_(float('nan'))
                graph.replay()
                case.check(output)
                valid = torch.arange(case.context, device='cuda')[None, :] < case.lengths
                assert torch.isnan(output[~valid]).all(), 'write beyond per-query context'
            if heads == 32 and page == 64:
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
        'head_dim:128,page_kv:64,max_context_len:256,is_varlen:1,'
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
    command = [sys.executable, str(Path(__file__).with_name('run_deep_gemm.py')),
               '--format', spec, '--require_supported']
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
    assert parsed['max_context_len'] == 256
    env.pop('PPU_LIB_SHOW_PARAMS')
    command[3] = cases[0]
    replayed = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=180)
    assert replayed.returncode == 0 and 'Accuracy check passed' in replayed.stdout, replayed.stdout
    print('PASS grouped FP4 allocation and dump/replay', flush=True)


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
    test_paged_mqa_metadata_scan()
    test_paged_mqa_logits_loop()
    test_mqa_avg_logits_loop()
    test_sparse_mqa_logits_loop()
    test_sparse_input_contracts()
    test_sparse_workspace()
    test_fp4_sparse_q4()
    test_paged_fp4_varlen_metadata_scan()
    test_paged_fp4_varlen_replay()
