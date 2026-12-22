import random
import torch
from typing import Tuple
import os

import deep_gemm
from deep_gemm import bench_kineto, get_m_alignment_for_contiguous_layout
from deep_gemm.utils.math import ceil_div
from utils import calc_diff, construct, construct_contiguous_grouped, construct_grouped_masked
from utils import test_gemm, test_m_grouped_gemm_contiguous, test_m_grouped_gemm_masked, test_m_grouped_gemm_nopad
from utils import set_acc_check, get_acc_check, set_benchmark, get_benchmark, is_ppu1v5_device


def test_bf16_layout_benchmark(capfd):
    previous = get_benchmark()
    try:
        set_benchmark(True)
        cases = [('nt', 127, 136)]
        if is_ppu1v5_device():
            cases.extend([('nn', 128, 1), ('tn', 127, 136), ('tt', 1, 128)])
        for layout, m, n in cases:
            test_gemm(dict(data_type=torch.bfloat16, m=m, n=n, k=128, layout=layout))
            assert 'TFLOPS' in capfd.readouterr().out
    finally:
        set_benchmark(previous)


def _is_m890p_39cu(prop):
    return prop.name == 'ZW-M890P' and prop.multi_processor_count == 39


def _default_bf16_launch_env():
    import sys

    env = dict(os.environ, show_log='1', DG_BF16_ADAPTIVE='1', PYTHONPATH=os.pathsep.join(sys.path))
    for key in ('SAIL_DEEPGEMM_LUT_PATH', 'DG_TILE_CANDIDATES', 'DG_TILE_COST_RATIO',
                'DG_M512_OVH_K', 'DG_BF16_MEMORY_TUNING'):
        env.pop(key, None)
    return env


def test_bf16_dense_launches(tmp_path):
    import re
    import subprocess
    import sys

    if not is_ppu1v5_device():
        import pytest
        pytest.skip('requires M890')
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    extent = 256 * sms + 64  # One extra square tile row pushes the grid into a ninth wave.
    limited = sms - 3
    tn_cases = f"""
        DenseGemm,data_type:bf16,layout:tn,m:{extent},n:2048,k:4096
        DenseGemm,data_type:bf16,layout:tn,m:2048,n:{extent},k:4096
        DenseGemm,data_type:bf16,layout:tn,m:2048,n:2048,k:128
        DenseGemm,data_type:bf16,layout:tn,m:{extent},n:2048,k:4096,num_sms:{limited}
        DenseGemm,data_type:bf16,layout:tn,m:{extent},n:2048,k:4096,configs:[{sms},128,256,64,64,64,4]
    """
    cases = tmp_path / 'launch.list'
    cases.write_text("""
        DenseGemm,data_type:bf16,layout:tt,m:33,n:95,k:128
        DenseGemm,data_type:bf16,layout:tn,m:512,n:512,k:128,num_sms:4,configs:[4,128,128,64,32,64,2]
        DenseGemm,data_type:bf16_bf16_fp32,layout:nn,m:192,n:256,k:128,accumulate:alias
        DenseGemm,data_type:bf16,m:1,n:12,k:7168,num_sms:12
        DenseGemm,data_type:bf16,m:1,n:12,k:7168,num_sms:4
        DenseGemm,data_type:bf16,layout:tn,m:128,n:16384,k:7168
        DenseGemm,data_type:bf16,layout:tt,m:152,n:3840,k:7168
        DenseGemm,data_type:bf16,layout:nn,m:450,n:4096,k:1024
        DenseGemm,data_type:bf16,layout:tt,m:112,n:2816,k:512
        DenseGemm,data_type:bf16,layout:nn,m:8,n:4096,k:4096
        DenseGemm,data_type:bf16,layout:tn,m:8,n:4096,k:4096
        DenseGemm,data_type:bf16,layout:tt,m:4096,n:8,k:4096
        DenseGemm,data_type:bf16,m:128,n:128,k:128,configs:[0,128,128,64,32,64,2],expect_error:must be positive
    """ + tn_cases)
    # The profiler reads its environment once per process. Run one launch per valid case.
    runner = os.path.join(os.path.dirname(__file__), 'run_deep_gemm.py')
    env = dict(_default_bf16_launch_env(), PPU_LIB_SHOW_PARAMS='1')
    cmd = [sys.executable, runner, '--caselist', cases, '--disable_acc', '--require_supported']
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True)
    log = result.stdout
    assert result.returncode == 0, log
    records = re.findall(r'\[DeepGemm\] --format=(DenseGemm,.*)', log)
    assert len(records) == 17, log  # Rejected configs must not produce replay records.
    assert 'data_type:bf16_bf16_fp32' in records[2] and 'accumulate:alias' in records[2], log
    blocks = [int(x) for x in re.findall(r'threadblock_count:(\d+)', log)]
    tiles = [tuple(map(int, dims)) for dims in re.findall(
        r'ThreadblockShape\[(\d+), (\d+), \d+\], WarpShape\[\d+, (\d+),', log)]
    bm, bn, _ = tiles[0]
    assert len(blocks) == len(records) and blocks[0] == ceil_div(33, bm) * ceil_div(95, bn), log
    assert blocks[1] == 4 and blocks[3] == 12 and 0 < blocks[4] <= 4, log
    assert blocks[-5:] == [sms, sms, min(64, sms), limited, sms], log
    assert tiles[-5:] == [(320, 256, 64), (256, 320, 80), (256, 256, 64),
                         (256, 256, 64), (128, 256, 64)], log
    tiles = tiles[:-5]
    assert any(launch.startswith('[128, 16384, 7168]') and 'waves:1,' in launch
               for launch in log.split('problem:')), log
    # Long-K TT and short-K NN both fit a single wave of square tiles.
    assert [tile[:2] for tile in tiles[-6:-4]] == [(128, 128), (256, 256)], log
    # Wide TT warps need at least four columns to keep the block busy.
    _, bn, wn = tiles[-4]
    assert wn <= 64 or bn >= 4 * wn, log
    # Small M (or N after swapping axes) should not fall back to a full 128x128 tile.
    assert (tiles[-3][0], tiles[-2][0], tiles[-1][1]) == (16, 32, 16), log
    assert log.count('[DenseGemm_BF16_GemV:]') == 1, log


def _bf16_launches(tmp_path, cases, adaptive):
    import subprocess
    import sys

    if not is_ppu1v5_device():
        import pytest
        pytest.skip('requires M890')
    path = tmp_path / 'launch.list'
    path.write_text(''.join(
        f'DenseGemm,data_type:bf16,layout:{layout},m:{m},n:{n},k:{k}\n'
        for layout, m, n, k in cases))
    runner = os.path.join(os.path.dirname(__file__), 'run_deep_gemm.py')
    env = dict(_default_bf16_launch_env(), DG_BF16_ADAPTIVE=str(adaptive))
    cmd = [sys.executable, '-u', runner, '--caselist', path, '--require_supported']
    for flags in ([], ['--disable_acc']):
        if flags:
            env['show_log'] = '1'
        else:
            env.pop('show_log', None)
        result = subprocess.run(cmd + flags, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        assert result.returncode == 0, result.stdout

    # Check numerical results on every supported device. Exact tiles apply to full M890P only.
    if not _is_m890p_39cu(torch.cuda.get_device_properties(0)):
        return
    launches = result.stdout.split('[DenseGemm_BF16_')[1:]
    assert len(launches) == len(cases), result.stdout
    for (layout, m, n, k), log in zip(cases, launches):
        assert f'problem:[{m},{n},{k}]' in log.replace(' ', ''), log
        if layout != 'nt' and not log.startswith('Buffered:'):
            assert f'layout:{layout}' in log, log
        yield (layout, m, n, k), log


def test_bf16_small_k_launches(tmp_path):
    cases = {
        ('nt', 1025, 2048, 1024): (128, 256, 64, 64),
        ('nn', 1025, 1024, 2048): (128, 256, 64, 32),
        ('tn', 2048, 1024, 1025): (256, 256, 64, 64),
    }
    for case, log in _bf16_launches(tmp_path, cases, 1):
        bm, bn, wm, wn = cases[case]
        assert f'ThreadblockShape[{bm}, {bn}, 64], WarpShape[{wm}, {wn}, 64], num_stages:3' in log, log


def test_bf16_buffered_launches(tmp_path):
    # Positive and negative dispatch checks paired with their own input shapes.
    nt_four_stage = 'ThreadblockShape[256, 128, 64], WarpShape[64, 64, 64], num_stages:4'
    single_m = 'ThreadblockShape[256, 64, 64], WarpShape[64, 32, 64], num_stages:5'
    selected = {
        ('nt', 128, 7168, 5376): 'ThreadblockShape[128, 192, 64], WarpShape[32, 48, 64]',
        ('nn', 128, 5376, 7168): 'ThreadblockShape[128, 192, 64], WarpShape[32, 48, 64]',
        ('nt', 256, 5120, 5120): 'ThreadblockShape[256, 160, 64], WarpShape[32, 80, 64]',
        ('nn', 1025, 4096, 4096): 'ThreadblockShape[160, 256, 64]',
        ('tn', 4096, 2048, 257): 'Buffered:',
        ('nt', 193, 2048, 4096): 'ThreadblockShape[128, 64, 64]',
        ('nt', 256, 2048, 7168): single_m,
        ('nn', 256, 2048, 7168): single_m,
        # Retain the wave tile if the candidate exceeds 39 CTAs (28 to 56) or reduces coverage (72 to 36).
        ('nt', 585, 1792, 2048): 'ThreadblockShape[160, 256, 64]',
        ('nt', 513, 4608, 2048): 'ThreadblockShape[160, 256, 64]',
        # Keep the deeper tile when widening M or leaving a wider N warp partially filled.
        ('nt', 529, 1152, 1536): 'ThreadblockShape[160, 128, 128]',
        ('nt', 736, 1040, 32768): 'ThreadblockShape[192, 128, 128]',
        ('nt', 529, 1280, 2880): 'ThreadblockShape[192, 128, 64]',
        ('nt', 624, 1280, 2880): 'ThreadblockShape[128, 192, 64]',
        # Wide-N dispatch must keep the selected pipeline even at short K.
        ('nt', 96, 79872, 1024): 'ThreadblockShape[128, 256, 64], WarpShape[64, 64, 64], num_stages:4',
        ('nt', 256, 65536, 2048): 'ThreadblockShape[256, 256, 64], WarpShape[64, 64, 64], num_stages:3',
        ('nt', 624, 1536, 7168): nt_four_stage,
        ('nt', 736, 1536, 7168): nt_four_stage,
        ('nt', 736, 1536, 6144): nt_four_stage,
        ('nn', 64, 5248, 4096): 'ThreadblockShape[64, 128, 64]',
        ('nn', 191, 2048, 2056): 'ThreadblockShape[64, 64, 64]',
        ('nt', 192, 2048, 3080): 'ThreadblockShape[128, 64, 64]',
        ('nn', 191, 2048, 8192): 'ThreadblockShape[64, 64, 64]',
    }
    excluded = {
        ('nt', 193, 4096, 4096): 'ThreadblockShape[256, 160, 64]',
        ('nn', 640, 4096, 4096): 'ThreadblockShape[160, 256, 64]',
        ('nt', 1025, 2048, 2048): 'ThreadblockShape[160, 256, 64]',
        ('nt', 640, 256, 4096): 'ThreadblockShape[160, 256, 64]',
        ('nn', 1024, 512, 4096): 'ThreadblockShape[128, 256, 64]',
        ('tn', 4097, 2048, 4096): 'Buffered:',
        ('tn', 4096, 2056, 4096): 'Buffered:',
        ('nt', 192, 2048, 4096): 'ThreadblockShape[128, 64, 64]',
        ('nn', 191, 2048, 2048): 'ThreadblockShape[64, 64, 64]',
        ('nn', 191, 2048, 4096): 'ThreadblockShape[64, 64, 64]',
        ('nn', 191, 2048, 7680): 'ThreadblockShape[64, 64, 64]',
        ('nn', 64, 5376, 7168): 'ThreadblockShape[64, 128, 64]',
        ('nn', 64, 6144, 2056): 'ThreadblockShape[64, 128, 64]',
    }
    cases = {**selected, **excluded}
    for adaptive in (1, 0):
        for case, log in _bf16_launches(tmp_path, cases, adaptive):
            assert (cases[case] in log) == (bool(adaptive) and case in selected), (case, log)
            if adaptive and cases[case] == single_m:
                assert 'unroll_load_warps:2' in log, (case, log)


def test_bf16_buffered_offsets(monkeypatch):
    if not is_ppu1v5_device():
        import pytest
        pytest.skip('requires M890')
    monkeypatch.setenv('DG_BF16_ADAPTIVE', '1')
    cases = (
        ('nt', 32, 5120, 5120), ('nt', 64, 4096, 4096),
        ('nt', 128, 7168, 5376), ('nt', 256, 5120, 5120), ('nn', 1025, 4096, 4096),
        ('nn', 4097, 4096, 4096), ('tn', 4097, 2048, 4096),
        ('tn', 4096, 2048, 257), ('tn', 5376, 7168, 193), ('nt', 4097, 16384, 4096),
        ('nt', 5377, 21504, 5376),
    )
    for layout, m, n, k in cases:
        gemm = getattr(deep_gemm, 'bf16_gemm_' + layout)
        a = torch.randn((k, m) if layout == 'tn' else (m, k), device='cuda', dtype=torch.bfloat16)
        b = torch.randn((n, k) if layout == 'nt' else (k, n), device='cuda', dtype=a.dtype)
        expected = torch.empty(m, n, device='cuda', dtype=a.dtype)
        gemm(a, b, expected)
        if layout == 'nt':
            reference = (a.float() @ b.float().T).to(expected.dtype)
        elif layout == 'nn':
            reference = (a.float() @ b.float()).to(expected.dtype)
        else:
            reference = (a.float().T @ b.float()).to(expected.dtype)
        assert calc_diff(expected, reference) < 1e-3
        for offset in (1, 8):
            buf = torch.full((m * n + 256 * n + 16,), -123, device='cuda', dtype=a.dtype)
            out = buf[offset:offset + m * n].view(m, n)
            gemm(a, b, out)
            assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
            assert (buf[:offset] == -123).all() and (buf[offset + m * n:] == -123).all()


def _bf16_cute_free_launches(cases, env):
    import subprocess
    import sys

    runner = os.path.join(os.path.dirname(__file__), 'run_deep_gemm.py')
    cmd = [sys.executable, '-u', runner, '--caselist', '/dev/stdin', '--require_supported']
    result = subprocess.run(cmd, input='\n'.join(cases) + '\n', env=env, stdout=subprocess.PIPE, text=True)
    assert result.returncode == 0, result.stdout
    assert f'executed={len(cases)}, skipped=0, failures=0' in result.stdout, result.stdout
    reports = result.stdout.split('\nProfiling ')[1:]
    assert len(reports) == len(cases), result.stdout
    for spec, report in zip(cases, reports):
        if 'graph_replays:' in spec:
            count = int(spec.split('graph_replays:')[1].split(',')[0])
            assert report.count('Passed graph replay ') == count, report
    # Accumulation cases also launch a no-C control. Check the first launch of each case.
    return [report.split('[DenseGemm_BF16_CuteFree:]')[1] for report in reports]


def test_bf16_specialized_launches():
    if not torch.cuda.is_available() or not is_ppu1v5_device():
        import pytest
        pytest.skip('requires PPU1.5')
    prop = torch.cuda.get_device_properties(0)
    sms = prop.multi_processor_count
    cases = f"""
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:32768,n:2048,k:128,accumulate:alias,pattern:rounding,graph_replays:2
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:32768,n:2048,k:192,accumulate:separate,pattern:pipeline,graph_replays:2
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:32768,n:2048,k:256,accumulate:alias,pattern:pipeline,graph_replays:2
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:131072,n:2048,k:8192,accumulate:alias,pattern:pipeline
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:2048,n:4096,k:4096,accumulate:alias,pattern:rounding,graph_replays:3
        DenseGemm,data_type:bf16_bf16_fp32,layout:nn,m:2048,n:2048,k:512,accumulate:separate,pattern:pipeline,graph_replays:3
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:2056,n:4104,k:4097,accumulate:separate,pattern:pipeline,graph_replays:2
        DenseGemm,data_type:bf16,layout:tn,m:2048,n:512,k:4096,pattern:pipeline
        DenseGemm,data_type:bf16,layout:tn,m:2048,n:512,k:8192,pattern:pipeline
        DenseGemm,data_type:bf16,layout:tn,m:2048,n:512,k:4096,pattern:pipeline,configs:[{sms},128,128,64,32,64,4]
        DenseGemm,data_type:bf16,layout:tn,m:2048,n:512,k:4096,pattern:pipeline,num_sms:{min(32, sms - 1)}
        DenseGemm,data_type:bf16,layout:tn,m:2048,n:512,k:4096,pattern:pipeline,accumulate:alias
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:2048,n:512,k:4096,pattern:pipeline
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:2048,n:512,k:4096,pattern:pipeline,accumulate:alias,graph_replays:2
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:2048,n:512,k:8192,pattern:pipeline,accumulate:separate,graph_replays:2
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:2048,n:512,k:4096,pattern:pipeline,accumulate:separate,offset_c:2
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:2048,n:512,k:4096,pattern:pipeline,accumulate:alias,num_sms:{min(32, sms - 1)}
        DenseGemm,data_type:bf16_bf16_fp32,layout:tn,m:2048,n:512,k:4096,pattern:pipeline,accumulate:alias,configs:[{sms},128,128,64,32,64,4]
    """.split()
    assert len(cases) == 18
    compact = 'DenseGemm,data_type:bf16,layout:nt,m:3712,n:2048,k:2048'
    budgets = [sms, sms - 1] + [n for n in (32, 31) if n < sms - 1]
    compact_cases = [compact] + [f'{compact},num_sms:{n}' for n in budgets[1:]]
    launches = _bf16_cute_free_launches(cases + compact_cases, _default_bf16_launch_env())
    for case in launches[:4]:
        assert 'ThreadblockShape[256, 256, 32], WarpShape[64, 64, 32], num_stages:8' in case, case
    # Both the 120 regular blocks and the 136 compact blocks must take four waves.
    for budget, case in zip(budgets, launches[len(cases):]):
        fits = ceil_div(120, budget) == ceil_div(136, budget) == 4
        assert ('ThreadblockShape[224, 256, 64]' in case) == fits, (budget, case)
        if fits:
            assert 'waves:4,' in case, case
    for case in launches[4:6]:
        assert 'ThreadblockShape[256, 256, 64], WarpShape[64, 64, 64], num_stages:4' in case, case
    fc2 = launches[7:len(cases)]
    wide = 'ThreadblockShape[128, 256, 64], WarpShape[64, 64, 64], num_stages:4'
    for i, case in enumerate(fc2):
        assert (wide in case) == (_is_m890p_39cu(prop) and i in (0, 1, 6, 7)), case
    assert 'ThreadblockShape[128, 128, 64], WarpShape[32, 64, 64], num_stages:4' in fc2[2], fc2[2]


def test_bf16_vector_and_indexer_dispatch(tmp_path):
    if not torch.cuda.is_available() or not is_ppu1v5_device():
        import pytest
        pytest.skip('requires PPU1.5')
    prop = torch.cuda.get_device_properties(0)
    sms, name = prop.multi_processor_count, prop.name
    full_m890p = _is_m890p_39cu(prop)
    env = _default_bf16_launch_env()
    vector = 'force_vector_d:1'

    tile = f'configs:[{sms},320,256,64,80,64,3]'
    vector_cases = {}
    for m, offsets, patterns in ((4096, (0, 2), ('random', 'pipeline')),
                                 (8192, (2, 0), ('pipeline', 'pipeline'))):
        base = f'DenseGemm,data_type:bf16,layout:nn,m:{m},n:8192,k:256'
        for offset, pattern in zip(offsets, patterns):
            vector_cases[f'{base},offset_d:{offset},pattern:{pattern}'] = offset == 0
        vector_cases[f'{base},pattern:pipeline,{tile}'] = False
        vector_cases[f'{base},pattern:pipeline,num_sms:{sms - 1}'] = False

    indexer = 'DenseGemm,data_type:bf16,m:8192,n:640,k:2048,check_api:1,pattern:pipeline'
    explicit = indexer + f',configs:[{sms},256,128,64,64,64,4]'
    index_cases = [indexer, explicit, indexer + f',num_sms:{sms - 1}', indexer + ',offset_d:2']
    fc2 = 'DenseGemm,data_type:bf16,layout:tn,m:2048,n:512,k:4096,pattern:pipeline'
    shifted = [fc2 + ',offset_a:1', fc2 + ',offset_b:1', fc2 + ',offset_d:2']
    tn_grid = f'DenseGemm,data_type:bf16,layout:tn,m:{256 * sms + 64},n:2048,k:4096,pattern:pipeline'
    tn_controls = [tn_grid + ',offset_d:2', tn_grid + ',accumulate:bias']

    narrow = 'DenseGemm,data_type:bf16,m:1024,n:1152,k:6144,check_api:1,pattern:pipeline'
    audio = 'DenseGemm,data_type:bf16,m:585,n:1280,k:5120,check_api:1,pattern:pipeline'
    # The same grid fits even when K falls between the measured depths.
    narrow_cases = {narrow.replace('k:6144', f'k:{k}'): (256, 128, 4) for k in (4304, 4992, 5120, 5248, 6144)}
    # A partial fourth M tile still fits in one wave. A fifth does not.
    narrow_cases[narrow.replace('m:1024', 'm:1023') + ',graph_replays:2'] = (256, 128, 4)
    narrow_cases[narrow + ',layout:nn'] = (256, 128, 3)
    narrow_cases[narrow.replace('n:1152', 'n:1280') + ',layout:tn'] = (192, 128, 3)
    narrow_cases[audio] = (128, 192, 3)
    tuned = 'DenseGemm,data_type:bf16,m:4096,n:1152,k:2048,check_api:1,pattern:pipeline'
    layouts = [tuned, tuned + ',layout:nn', tuned + ',layout:tn']
    controls = [case + suffix for case in (narrow, tuned)
                for suffix in (f',num_sms:{sms - 1}', ',offset_d:2', ',layout:tt', ',accumulate:alias')]
    controls += [case.replace('bf16,', 'bf16_bf16_fp32,') for case in (narrow, tuned)]
    controls += [narrow.replace('m:1024', 'm:1025'), tuned + ',accumulate:separate,c_broadcast:1',
                 narrow + f',configs:[{sms},256,256,64,64,64,4]', tuned + f',configs:[{sms},256,128,32,128,32,4]']

    width = 384 * (3 * sms // 8)
    wide_cases = [f'DenseGemm,data_type:bf16,m:{m},n:{width},k:1536,check_api:1,pattern:pipeline' for m in (740, 900)]
    parallel = 'DenseGemm,data_type:bf16,m:256,n:1280,k:8192,layout:tn,pattern:pipeline,graph_replays:3'
    packed = parallel.replace('layout:tn', 'layout:nt,check_api:1')
    partial_m = 'DenseGemm,data_type:bf16,m:780,n:2048,k:1280,check_api:1,pattern:pipeline,graph_replays:2'
    streaming = 'DenseGemm,data_type:bf16,m:128,n:2048,k:8192,layout:nn,pattern:pipeline,graph_replays:2'
    persistent = tuned.replace('k:2048', 'k:8192') + ',layout:nn,graph_replays:2'
    tail = 'DenseGemm,data_type:bf16,m:4096,n:4304,k:1024,layout:tn,pattern:pipeline,graph_replays:2'
    sku_cases = []
    if full_m890p:
        sku_cases = [
            f'DenseGemm,data_type:bf16,layout:{layout},m:{m},n:{n},k:{k},pattern:pipeline,graph_replays:2'
            for layout, m, n, k in [('nn', 4, 1152, 8192), ('tn', 32, 1152, 8192),
                                    ('nt', 8192, 1152, 2048), ('nt', 64, 7168, 8192),
                                    ('nt', 20, 6144, 4096), ('nt', 1208, 3584, 4096),
                                    ('nt', 1982, 1024, 8192), ('nn', 4161, 1024, 2048)]
        ]

    # One process per environment so the LUT and tuning flags stay isolated.
    cases = [*vector_cases, *index_cases, *shifted, *tn_controls, *narrow_cases, *layouts, *controls,
             *wide_cases, parallel, parallel + ',offset_d:2', packed, partial_m, streaming, persistent,
             tail, tail + ',offset_d:2', *sku_cases]
    logs = dict(zip(cases, _bf16_cute_free_launches(cases, env)))
    saw_vector = False
    for spec, eligible in vector_cases.items():
        case = logs[spec]
        wide_tile = 'ThreadblockShape[320, 256, 64]' in case
        assert (vector in case) == (full_m890p and eligible and wide_tile), case
        saw_vector |= vector in case
    assert saw_vector == full_m890p

    wide = 'ThreadblockShape[256, 320, 64], WarpShape[64, 80, 64], num_stages:3'
    for spec in index_cases:
        assert (wide in logs[spec]) == (full_m890p and spec == indexer), logs[spec]

    # All devices run the numerical checks above. These launch choices depend on a 39-CU grid.
    if full_m890p:
        for spec, (bm, bn, stages) in narrow_cases.items():
            case = logs[spec]
            assert f'ThreadblockShape[{bm}, {bn}, 64]' in case and f'num_stages:{stages}' in case, case
            if stages == 4:
                assert 'm_group:1' in case, case
        assert 'b_cache_policy:1, nonpersistent:1' in logs[audio], logs[audio]

        # Four M tiles leave the second wave underfilled. Five fill nearly both waves.
        underfilled, full = (logs[spec] for spec in wide_cases)
        wide_nt = 'ThreadblockShape[192, 384, 64]'
        assert wide_nt not in underfilled, underfilled
        assert wide_nt in full and vector in full, full

        swizzled = logs[parallel]
        assert 'unroll_load_warps:2' in swizzled and 'nonpersistent:1' in swizzled, swizzled
        assert 'unroll_load_warps:' not in logs[parallel + ',offset_d:2'], logs[parallel + ',offset_d:2']
        assert 'ThreadblockShape[128, 80, 128], WarpShape[16, 80, 128]' in logs[packed], logs[packed]
        assert 'WarpShape[32, 64, 64]' in logs[partial_m] and 'unroll_load_warps:2' in logs[partial_m], logs[partial_m]
        assert 'b_cache_policy:3, nonpersistent:1' in logs[streaming], logs[streaming]
        assert vector in logs[tail] and vector not in logs[tail + ',offset_d:2']
        nt, nn, tn = (logs[spec] for spec in layouts)
        for case in (nt, nn, tn):
            assert 'ThreadblockShape[512, 128, 64], WarpShape[64, 64, 64]' in case, case
            assert 'm_group:1' in case and vector in case, case
        assert 'unroll_load_warps:' not in nt, nt
        assert all('unroll_load_warps:1' in case for case in (nn, tn))
        assert 'ThreadblockShape[512, 128, 64]' in logs[persistent], logs[persistent]
        assert 'unroll_load_warps:2' in logs[persistent] and 'nonpersistent:0' in logs[persistent], logs[persistent]
        tiny, deep, packed_nt, measured, single_row, same_waves, narrow_nt, narrow_nn = (logs[s] for s in sku_cases)
        assert 'ThreadblockShape[16,' in tiny, tiny
        assert 'num_stages:4' in deep and 'unroll_load_warps:2' in deep, deep
        assert 'ThreadblockShape[320, 192, 64]' in packed_nt and 'm_group:1' in packed_nt, packed_nt
        assert 'ThreadblockShape[64, 192, 64]' in measured and 'num_stages:7' in measured, measured
        assert f'tiles_m:1, tiles_n:{sms}' in single_row, single_row
        assert wide_nt not in same_waves, same_waves
        assert 'waves:1,' in narrow_nt and 'nonpersistent:1' in narrow_nt, narrow_nt
        assert 'waves:2,' in narrow_nn and vector not in narrow_nn, narrow_nn

    adaptive_off, fc2_off, narrow_off, tuned_off, tn_off = _bf16_cute_free_launches(
        [indexer, fc2, narrow, tuned, tn_grid], dict(env, DG_BF16_ADAPTIVE='0'))
    assert wide not in adaptive_off, adaptive_off
    for case in [tn_off, *(logs[s] for s in tn_controls)]:
        assert 'ThreadblockShape[256, 256, 64]' in case, case
    for case in [fc2_off, *(logs[s] for s in shifted)]:
        assert 'ThreadblockShape[128, 256, 64]' not in case, case
    for case in [narrow_off, tuned_off, *(logs[s] for s in controls)]:
        assert 'm_group:1' not in case, case

    memory_cases = [parallel, packed, streaming, audio]
    disabled = _bf16_cute_free_launches(memory_cases, dict(env, DG_BF16_MEMORY_TUNING='0'))
    for spec, off in zip(memory_cases, disabled):
        assert 'b_cache_policy:1, nonpersistent:0' in off, off
        tile = next(line for line in logs[spec].splitlines() if line.startswith('ThreadblockShape['))
        assert tile in off, off

    lut_path = tmp_path / f'{name}_bf16_densegemm.lut'
    lut_env = dict(env, SAIL_DEEPGEMM_LUT_PATH=str(tmp_path))
    lut_path.write_text('8192 640 2048 256 128 64 64 32 4\n1024 1152 6144 128 256 64 64 64 4\n')
    lut, explicit_case, narrow_lut = _bf16_cute_free_launches([indexer, explicit, narrow], lut_env)
    assert 'ThreadblockShape[256, 128, 64], WarpShape[64, 32, 64], num_stages:4' in lut, lut
    assert 'ThreadblockShape[256, 128, 64], WarpShape[64, 64, 64], num_stages:4' in explicit_case, explicit_case
    assert 'ThreadblockShape[128, 256, 64]' in narrow_lut and 'm_group:1' not in narrow_lut, narrow_lut
    lut_path.write_text('4096 1152 2048 128 256 64 64 64 4\n')
    external, = _bf16_cute_free_launches([tuned], lut_env)
    assert 'ThreadblockShape[128, 256, 64]' in external and 'm_group:1' not in external, external


def test_bf16_tn_tail_graph(monkeypatch):
    if not torch.cuda.is_available() or not is_ppu1v5_device():
        import pytest
        pytest.skip('requires PPU1.5')
    monkeypatch.setenv('DG_BF16_ADAPTIVE', '1')
    m, n, k = 131072, 4304, 5120
    opts = dict(device='cuda', dtype=torch.bfloat16)
    a = torch.ones((k, m), **opts)
    b = torch.zeros((k, n), **opts)
    # Only the last row contributes, so a wrong B pitch changes the answer.
    b[-1].copy_(torch.arange(n, device='cuda') % 127)
    storage = torch.full((m * n + 64,), -1, **opts)
    out = storage[:-64].view(m, n)
    mode, version = deep_gemm.get_compile_mode(), out._version
    try:
        deep_gemm.set_compile_mode(1)
        deep_gemm.bf16_gemm_tn(a, b, out)
    finally:
        deep_gemm.set_compile_mode(mode)
    assert out._version == version and (storage == -1).all()

    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    deep_gemm.bf16_gemm_tn(a, b, out)
    assert torch.cuda.max_memory_allocated() == allocated
    assert torch.equal(out, b[-1].expand_as(out))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        deep_gemm.bf16_gemm_tn(a, b, out)
    for _ in range(2):
        b[-1].add_(1)
        out.fill_(float('nan'))
        graph.replay()
        assert torch.equal(out, b[-1].expand_as(out))
        assert (storage[-64:] == -1).all()


def test_gemm_loop(d: torch.dtype) -> None:
    for m in (64, 128, 4096):
        for k, n in [(576, 7168), (7168, 2112), (1536, 24576), (512, 32768), (16384, 7168), (7168, 4096), (2048, 7168)]:
            args = {"m":m, "n":n, "k":k, "data_type":d}
            test_gemm(args)
    if d == torch.bfloat16:
        # Wide-N vocab projections: the two measured override bands plus the
        # gated fallback regions, with both BF16 and FP32 outputs.
        for m in (1, 32, 64, 96, 128, 256):
            for data_type in (torch.bfloat16, 'bf16_bf16_fp32'):
                test_gemm({"m": m, "n": 129280, "k": 5120, "data_type": data_type})
        for m in (96, 128, 256):
            for data_type in (torch.bfloat16, 'bf16_bf16_fp32'):
                test_gemm({"m": m, "n": 129280, "k": 2048, "data_type": data_type})
        for args in ({"m": 1024, "n": 65536, "k": 2048, "data_type": torch.bfloat16},
                     {"m": 64, "n": 65280, "k": 5120, "data_type": torch.bfloat16},
                     {"m": 1025, "n": 129280, "k": 5120, "data_type": torch.bfloat16},
                     {"m": 256, "n": 151936, "k": 5120, "data_type": torch.bfloat16}):
            test_gemm(args)
    print("Passed\n")

def test_m_grouped_gemm_contiguous_loop(d: torch.dtype) -> None:
    for num_groups, expected_m_per_group, k, n in ((4, 8192, 7168, 4096), (4, 8192, 2048, 7168),
                                                    (8, 4096, 7168, 4096), (8, 4096, 2048, 7168),
                                                    (32, 256, 7168, 4096), (32, 256, 2048, 7168)):
        args = {"groups":num_groups,"m":num_groups*expected_m_per_group, "n":n, "k":k, "data_type":d, "distribution": "uniform"}
        test_m_grouped_gemm_contiguous(args)

    if d == torch.bfloat16 and "M890" in torch.cuda.get_device_name():
        # Pair each expert row distribution with its (N, K) shapes.
        cases = (
            ([3328] * 12, ((3072, 4096),)),
            ([768] * 4 + [512] * 10, ((3072, 3584), (3584, 3072), (1024, 1024))),
            ([256] * 32 + [0] * 24, ((3072, 3584), (3584, 3072), (1024, 1024), (400, 896), (896, 400))),
            ([640] * 10, ((456, 64), (136, 64), (456, 192), (456, 128), (448, 128), (136, 136), (137, 64))),
            ([147] * 16 + [146] * 40, ((1024, 1024),)),
        )
        for lengths, shapes in cases:
            groups, m = len(lengths), sum(lengths)
            active_groups = sum(length > 0 for length in lengths)
            for n, k in shapes:
                # Compact BF16 requires aligned N and K. Use expert IDs for the odd-N case.
                compact = n % 8 == 0 and k % 8 == 0
                for mode in ("none", "separate", "alias"):
                    print(f"Grouped BF16 E={groups} active={active_groups} sumT={m} N={n} K={k} "
                          f"layout={'psum' if compact else 'expert_ids'} accumulate={mode}", flush=True)
                    test_m_grouped_gemm_contiguous({
                        "data_type": d, "groups": groups, "m": m, "n": n, "k": k,
                        "distribution": lengths, "accumulate": mode, "use_psum_layout": compact,
                        "b_layout": "k_major",
                    })
    print("Passed\n")


def test_m_grouped_gemm_masked_loop(d: torch.dtype) -> None:
    # Test correctness
    # num_groups, expected_m_per_group, k, n = 4, 2, 128, 64
    for num_groups, expected_m_per_group in ((1, 1024), (2, 512), (4, 256)):
        for k, n in ((7168, 4096), (2048, 7168), ):
            for enable_sbo_overlap in (False, True):
                args = {"groups":num_groups,"m":num_groups*expected_m_per_group, "n":n, "k":k, "data_type":d, "distribution": "uniform", "max_m": 2048,
                        "enable_sbo_overlap":enable_sbo_overlap}
                test_m_grouped_gemm_masked(args)
    print('passed\n')


def test_m_grouped_gemm_nopad_loop(d: torch.dtype) -> None:
    for num_groups, expected_m_per_group in ((256, 1), (256, 4), (256, 16), (256, 32), (128, 8), (128, 64), (128, 1024)):
        for k, n in ((7168, 4096), (2048, 7168), (256, 768), (512, 128)):
    # num_groups, expected_m_per_group, k, n = 256, 1, 7168, 4096
            args = {"groups":num_groups,"m":num_groups*expected_m_per_group, "n":n, "k":k, "data_type":d, "distribution": "uniform"}
            test_m_grouped_gemm_nopad(args)

    print("Passed\n")


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    random.seed(0)

    print('Library path:')
    print(f' > {deep_gemm.__path__}\n')

    set_acc_check(1)

    import argparse

    parser = argparse.ArgumentParser(description="Process some files.")
    parser.add_argument('--func', default=None, nargs="*", choices=["DenseGemm","GroupedContiguous", "GroupedMasked", "GroupedNoPad"], required=False, help='target test func')
    parser.add_argument('--benchmark', default=False, action="store_true", required=False, help='specify if run benchmark')

    args = parser.parse_args()
    set_benchmark(args.benchmark)
    if args.func is not None:
        for item in args.func:
            if "GroupedContiguous" in item:
                test_m_grouped_gemm_contiguous_loop(torch.int8)
                test_m_grouped_gemm_contiguous_loop(torch.bfloat16)
            elif "GroupedMasked" in item:
                test_m_grouped_gemm_masked_loop(torch.int8)
                test_m_grouped_gemm_masked_loop(torch.bfloat16)
            elif "GroupedNoPad" in item:
                test_m_grouped_gemm_nopad_loop(torch.int8)
                test_m_grouped_gemm_nopad_loop(torch.bfloat16)
            elif "DenseGemm" in item:
                test_gemm_loop(torch.int8)
                test_gemm_loop(torch.bfloat16)
            else:
                print("invalid test function\n")
    else:
        test_gemm_loop(torch.int8)
        test_m_grouped_gemm_contiguous_loop(torch.int8)
        test_m_grouped_gemm_masked_loop(torch.int8)
        test_m_grouped_gemm_nopad_loop(torch.int8)

        test_gemm_loop(torch.bfloat16)
        test_m_grouped_gemm_contiguous_loop(torch.bfloat16)
        test_m_grouped_gemm_masked_loop(torch.bfloat16)
        test_m_grouped_gemm_nopad_loop(torch.bfloat16)


