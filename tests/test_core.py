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


def test_bf16_dense_launches(tmp_path):
    import re
    import subprocess
    import sys

    if not is_ppu1v5_device():
        import pytest
        pytest.skip('requires M890')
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
    """)
    # The profiler reads its environment once per process. Run one launch per valid case.
    runner = os.path.join(os.path.dirname(__file__), 'run_deep_gemm.py')
    env = dict(os.environ, PPU_LIB_SHOW_PARAMS='1', show_log='1', PYTHONPATH=os.pathsep.join(sys.path))
    cmd = [sys.executable, runner, '--caselist', cases, '--disable_acc', '--require_supported']
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True)
    log = result.stdout
    assert result.returncode == 0, log
    records = re.findall(r'\[DeepGemm\] --format=(DenseGemm,.*)', log)
    assert len(records) == 12, log  # Rejected configs must not produce replay records.
    assert 'data_type:bf16_bf16_fp32' in records[2] and 'accumulate:alias' in records[2], log
    blocks = [int(x) for x in re.findall(r'threadblock_count:(\d+)', log)]
    tiles = [tuple(map(int, dims)) for dims in re.findall(
        r'ThreadblockShape\[(\d+), (\d+), \d+\], WarpShape\[\d+, (\d+),', log)]
    bm, bn, _ = tiles[0]
    assert len(blocks) == len(records) and blocks[0] == ceil_div(33, bm) * ceil_div(95, bn), log
    assert blocks[1] == 4 and blocks[3] == 12 and 0 < blocks[4] <= 4, log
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


def test_bf16_small_k_launches(tmp_path):
    import subprocess
    import sys

    if not is_ppu1v5_device():
        import pytest
        pytest.skip("requires M890")
    cases = tmp_path / "small_k.list"
    cases.write_text("""
        DenseGemm,data_type:bf16,m:1025,n:2048,k:1024
        DenseGemm,data_type:bf16,layout:nn,m:1025,n:1024,k:2048
        DenseGemm,data_type:bf16,layout:tn,m:2048,n:1024,k:1025
    """)
    runner = os.path.join(os.path.dirname(__file__), "run_deep_gemm.py")
    env = dict(os.environ, show_log="1", DG_BF16_ADAPTIVE="1", PYTHONPATH=os.pathsep.join(sys.path))
    result = subprocess.run([sys.executable, runner, "--caselist", cases,
                             "--disable_acc", "--require_supported"],
                            env=env, stdout=subprocess.PIPE, text=True)
    log = result.stdout
    assert result.returncode == 0, log
    # Short-K tiles keep three stages: the 128-row NN tile also fills 36/39 CUs.
    assert log.count("ThreadblockShape[128, 256, 64], WarpShape[64, 64, 64], num_stages:3") == 1, log
    assert log.count("ThreadblockShape[128, 256, 64], WarpShape[64, 32, 64], num_stages:3") == 1, log
    assert log.count("ThreadblockShape[256, 256, 64], WarpShape[64, 64, 64], num_stages:3") == 1, log

    # Functional pass with the independent reference checker enabled.
    accurate_env = dict(env)
    accurate_env.pop("show_log", None)
    accurate = subprocess.run([sys.executable, runner, "--caselist", cases, "--require_supported"],
                              env=accurate_env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
    assert accurate.returncode == 0, accurate.stdout


def test_bf16_buffered_launches(tmp_path):
    import subprocess
    import sys

    if not is_ppu1v5_device() or torch.cuda.get_device_properties(0).multi_processor_count != 39:
        import pytest
        pytest.skip('requires full M890')
    cases = tmp_path / 'buffered_launches.list'
    cases.write_text("""
        DenseGemm,data_type:bf16,m:128,n:7168,k:5376
        DenseGemm,data_type:bf16,layout:nn,m:128,n:5376,k:7168
        DenseGemm,data_type:bf16,m:256,n:5120,k:5120
        DenseGemm,data_type:bf16,layout:nn,m:1025,n:4096,k:4096
        DenseGemm,data_type:bf16,layout:tn,m:4096,n:2048,k:257
    """)
    runner = os.path.join(os.path.dirname(__file__), 'run_deep_gemm.py')
    cmd = [sys.executable, runner, '--caselist', cases, '--disable_acc', '--require_supported']
    for adaptive in (1, 0):
        env = dict(os.environ, show_log='1', DG_BF16_ADAPTIVE=str(adaptive), PYTHONPATH=os.pathsep.join(sys.path))
        result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True)
        log = result.stdout
        assert result.returncode == 0, log
        if adaptive:
            assert log.count('ThreadblockShape[128, 192, 64], WarpShape[32, 48, 64]') == 2, log
        assert ('ThreadblockShape[256, 160, 64], WarpShape[32, 80, 64]' in log) == bool(adaptive), log
        assert ('ThreadblockShape[160, 256, 64], WarpShape[80, 32, 64]' in log) == bool(adaptive), log
        assert log.count('[DenseGemm_BF16_Buffered:] problem:[4096,2048,257]') == adaptive, log

        accurate_env = dict(env)
        accurate_env.pop("show_log", None)
        accurate = subprocess.run([sys.executable, runner, "--caselist", cases, "--require_supported"],
                                  env=accurate_env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
        assert accurate.returncode == 0, accurate.stdout


def test_bf16_buffered_offsets(monkeypatch):
    if not is_ppu1v5_device():
        import pytest
        pytest.skip('requires M890')
    monkeypatch.setenv('DG_BF16_ADAPTIVE', '1')
    cases = (
        ('nt', 128, 7168, 5376), ('nt', 256, 5120, 5120), ('nn', 1025, 4096, 4096),
        ('tn', 4096, 2048, 257), ('tn', 5376, 7168, 193), ('nt', 4097, 16384, 4096),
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
            buf = torch.full((m * n + 16,), -123, device='cuda', dtype=a.dtype)
            out = buf[offset:offset + m * n].view(m, n)
            gemm(a, b, out)
            assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
            assert (buf[:offset] == -123).all() and (buf[offset + m * n:] == -123).all()


def test_gemm_loop(d: torch.dtype) -> None:
    for m in (64, 128, 4096):
        for k, n in [(576, 7168), (7168, 2112), (1536, 24576), (512, 32768), (16384, 7168), (7168, 4096), (2048, 7168)]:
            args = {"m":m, "n":n, "k":k, "data_type":d}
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


