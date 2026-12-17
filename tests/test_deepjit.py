"""End-to-end tests with a fresh PPU JIT in each worker."""
import json
import os
import re
import shlex
from pathlib import Path
import subprocess
import sys

import pytest


def worker_env(cache):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('DG_JIT_', 'DJ_JIT_')) and k != 'HGGC_WARM_UP'}
    env['DG_JIT_CACHE_DIR'] = str(cache)
    return env


def run(cache, *modes, sdk=None):
    env = worker_env(cache)
    env['DG_JIT_COMPILE_THREADS'] = '2'
    for item in modes:
        env[item] = '1'
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker']
    if sdk is not None:
        cmd.append(str(sdk))
    subprocess.run(cmd, env=env, check=True, timeout=180)
    artifacts = {}
    for marker in (cache / 'cache').glob('*/.committed'):
        entry = marker.parent
        meta = json.loads((entry / 'meta.json').read_text())
        assert re.fullmatch(r'actlize-[0-9a-f]{8}', meta['config']['extra_signature'])
        assert meta['entry'] == (entry / 'entry').read_text().strip()
        assert (entry / 'kernel.cu').stat().st_size
        binary = (entry / 'kernel.hgbin').stat()
        assert binary.st_size
        artifacts[entry.name] = (binary.st_ino, binary.st_mtime_ns, meta['compiler'])
    assert artifacts
    return artifacts


def test_native_runtime(tmp_path):
    import deep_gemm as dg

    root = Path(__file__).resolve().parents[1]
    sdk = Path(dg.PPU_HOME).absolute()
    binary = tmp_path / 'jit_runtime_regression'
    subprocess.run([
        *shlex.split(os.environ.get('CXX', 'g++')), '-std=c++20', '-O1', '-DDJ_DISABLE_GIL=1',
        f'-I{root}/csrc', f'-I{root}/third-party/deep_jit/include',
        f'-I{sdk}/include', f'-L{sdk}/lib', f'-L{sdk}/lib64',
        str(root / 'tests/jit_runtime_regression.cpp'),
        '-lhggc', '-lhggcrt1', '-lhgrtc', '-ldl', '-pthread', '-o', str(binary),
    ], check=True, timeout=180)
    cache = tmp_path / 'artifacts'
    subprocess.run([str(binary)], cwd=tmp_path, env=worker_env(cache), check=True, timeout=120)
    assert len(list((cache / 'cache').glob('*/kernel.hgbin'))) == 1


def test_concurrent_cold_submission(tmp_path):
    import torch

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip('MegaMHC and streamed W4A8 require PPU1.5')
    # A GIL / submission-lock deadlock must time out outside the worker.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), '--concurrent'],
                   env=worker_env(tmp_path), check=True, timeout=240)
    for tag in ('ppu_mega_mhc_decode', 'fp8_grouped_deep_gemm_w4a8_streamed_core'):
        assert any((tmp_path / 'cache').glob(f'{tag}.*/.committed'))


def concurrent_worker():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import deep_gemm as dg
    import test_mega_mhc as mhc
    import test_w4a8 as w4
    import torch

    def submit(calls):
        torch.cuda.synchronize()
        ready = Barrier(2)

        def launch(call):
            torch.cuda.set_device(0)
            stream = torch.cuda.current_stream().cuda_stream
            ready.wait(timeout=30)
            call()
            return stream

        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(launch, calls)
        assert a == b
        torch.cuda.synchronize()

    cases = [mhc.make_case(tokens=64, hidden=5120, seed=seed) for seed in (2571, 2572)]
    submit([lambda i=i, o=o: dg.mega_mhc(**i, **o) for i, o, _ in cases])
    for inputs, outputs, _ in cases:
        ref = {k: v for k, v in inputs.items() if k != 'shared_sf_block_m'}
        mhc.check_correctness(mhc.logical_outputs(outputs), mhc.mhc_reference(**ref, sf_layout='bf16'), 'concurrent')

    cases = [w4._w4a8_nopad_problem([1024], 4096, 1024) for _ in range(2)]
    submit([call for _, _, _, call, *_ in cases])
    for _, _, out, _, reference, *_ in cases:
        assert w4.calc_diff(out, reference()) < .003


@pytest.mark.parametrize('operation', ['mqa', 'int8_split'])
def test_reinit_during_direct_compile(tmp_path, operation):
    import deep_gemm as dg
    import torch

    split = operation == 'int8_split'
    if split and torch.cuda.get_device_capability() != (8, 0):
        pytest.skip('INT8 MegaMoE requires SM80')

    # Pause HGCC after the native compiler releases the GIL. Do not keep a
    # Python get_jit() reference alive, which would hide a missing C++ owner.
    proxy = tmp_path / "compiler's path"
    proxy.write_text("""#!/bin/sh
if [ "$1" = kernel.cu ] && grep -Fq "$DG_TEST_TRIGGER" kernel.cu; then
    touch "$DG_TEST_DIR/entered"
    for i in $(seq 1 600); do
        [ -f "$DG_TEST_DIR/resume" ] && break
        sleep 0.1
    done
    [ -f "$DG_TEST_DIR/resume" ] || exit 1
fi
exec "$DG_TEST_HGCC" "$@"
""")
    proxy.chmod(0o700)
    env = worker_env(tmp_path / 'first')
    env.update(DG_TEST_DIR=str(tmp_path), DG_JIT_HGCC_COMPILER=str(proxy),
               DG_TEST_TRIGGER='void megamoe_int8_gemm1(' if split else '',
               DG_TEST_HGCC=str(Path(dg.PPU_HOME).absolute() / 'bin/hgcc'))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), '--reinit', operation],
                   env=env, check=True, timeout=300)
    tags = ('megamoe_int8_gemm1', 'megamoe_int8_dispatch_copy') if split else ('attention_mqa_logits_*',)
    for name in ('first', 'second'):
        for tag in tags:
            assert any((tmp_path / name / 'cache').glob(f'{tag}.*/.committed'))


def reinit_worker(operation):
    import torch

    if operation == 'int8_split':
        import test_mega_moe as moe
        with moe._process_group() as group, moe._smoke_sample(group, moe.INT8_CASES[0]) as sample:
            torch.cuda.synchronize()
            _reinit_during(sample.pipeline, dry_run=True)
            assert moe.calc_diff(sample.y, sample.reference(33)) < moe.MAX_DIFF
            # Only the next forward should use the new dry-run runtime.
            sample.y.fill_(321)
            sample.pipeline()
            assert (sample.y == 321).all()
        return

    import utils
    dtype = 'fp8' if torch.cuda.get_device_capability() == (8, 9) else 'int8'
    spec = f'MqaLogits,data_type:{dtype},seq_len_q:129,seq_len_kv:512,num_heads:64,head_dim:64'
    utils.set_ref_backend('device')
    utils.set_acc_check(True)
    utils.set_benchmark(False)
    torch.manual_seed(123)

    def run_mqa():
        torch.cuda.set_device(0)
        utils.test_mqa_logits(utils.parse_deepgemm_string_re(spec))
        torch.cuda.synchronize()

    _reinit_during(run_mqa)
    run_mqa()


def _reinit_during(call, dry_run=False):
    from concurrent.futures import ThreadPoolExecutor
    import time

    import deep_gemm as dg

    root = Path(os.environ['DG_TEST_DIR'])
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(call)
        try:
            deadline = time.monotonic() + 60
            while not (root / 'entered').exists():
                if future.done():
                    future.result()
                    raise AssertionError('cold compile did not reach HGCC')
                assert time.monotonic() < deadline
                time.sleep(0.02)
            os.environ['DG_JIT_CACHE_DIR'] = str(root / 'second')
            if dry_run:
                os.environ.update(DG_JIT_DRY_RUN='1', DG_JIT_COMPILE_THREADS='2')
            del os.environ['DG_JIT_HGCC_COMPILER']
            dg._C.init(str(Path(dg.__file__).parent))
        finally:
            (root / 'resume').touch()
        future.result()


def test_disk_hits_and_compiler_separation(tmp_path):
    first = run(tmp_path)
    assert run(tmp_path, 'DG_JIT_DISABLE_SHORTCUT_CACHE') == first
    assert run(tmp_path, 'HGGC_WARM_UP') == first
    both = run(tmp_path, 'DG_JIT_USE_HGRTC')
    assert first.items() <= both.items()
    assert any(v[-1] == 'HGRTC' for v in both.values())


@pytest.mark.parametrize('missing', ['kernel.hgbin', 'entry'])
def test_incomplete_precompile_cache(tmp_path, missing):
    primary, fallback = tmp_path / 'primary', tmp_path / 'fallback'
    first = run(primary, 'DG_JIT_DRY_RUN')
    entry = primary / 'cache' / next(iter(first))
    (entry / missing).unlink()
    env = worker_env(os.pathsep.join(map(str, (primary, fallback))))
    env.update(DG_JIT_DRY_RUN='1', DG_JIT_COMPILE_THREADS='2')
    subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker'],
                   env=env, check=True, timeout=180)
    assert (entry / '.committed').exists()
    replacement = fallback / 'cache' / entry.name
    assert (replacement / '.committed').exists()
    assert (replacement / missing).stat().st_size


def test_w4a8_reinit(tmp_path):
    import torch

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip('W4A8 requires PPU1.5')
    subprocess.run([sys.executable, str(Path(__file__).resolve()), '--w4a8-reinit'],
                   env=worker_env(tmp_path / 'first'), check=True, timeout=240)


def w4a8_reinit_worker():
    import deep_gemm as dg
    import test_w4a8 as w4
    import torch

    torch.manual_seed(378)
    # 128 groups require the separate computeBlockInfoKernel layout kernel.
    problems = [w4._w4a8_nopad_problem([1] * 128, 256, 768),
                w4._w4a8_nopad_problem([1024], 4096, 1024)]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    first = Path(os.environ['DG_JIT_CACHE_DIR'])
    expected = set()
    for root in (first, first.parent / 'second'):
        if root != first:
            os.environ['DG_JIT_CACHE_DIR'] = str(root)
            dg._C.init(str(Path(dg.__file__).parent))
        for _, _, out, call, reference, *_ in problems:
            if root != first:
                with pytest.raises(RuntimeError, match='must be warmed outside graph capture'):
                    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
                        call()
            with torch.cuda.stream(stream):
                out.zero_()
                call()
            stream.synchronize()
            assert w4.calc_diff(out, reference()) < .003
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                call()
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert w4.calc_diff(out, reference()) < .003
        artifacts = {p.parent.name for p in (root / 'cache').glob('*/.committed')}
        for tag in ('computeBlockInfoKernel', 'm_grouped_gemm_w4fa8_mma', 'fp8_grouped_deep_gemm_w4a8_streamed_core'):
            assert any(name.startswith(tag + '.') for name in artifacts)
        if root == first:
            expected = artifacts
        else:
            assert expected <= artifacts


def test_precompile_then_launch(tmp_path):
    prepared = run(tmp_path, 'DG_JIT_DRY_RUN')
    assert run(tmp_path) == prepared


def test_legacy_init_sdk(tmp_path, monkeypatch):
    import deep_gemm as dg

    # HGCC checks its installation relative to argv[0], so alias the full SDK.
    sdk = Path(dg.PPU_HOME).absolute()
    auto = tmp_path / 'auto'
    auto.symlink_to(sdk, target_is_directory=True)
    monkeypatch.setenv('PPU_SDK', str(auto))
    for name in ('DG_HGCC_COMPILER', 'DJ_HGCC_COMPILER'):
        monkeypatch.delenv(name, raising=False)

    explicit = run(tmp_path, sdk=sdk)
    assert {p for _, _, p in explicit.values()} == {str(sdk / 'bin/hgcc')}
    automatic = run(tmp_path)
    assert explicit.items() <= automatic.items()
    assert any(p == str(auto / 'bin/hgcc') for _, _, p in automatic.values())

    # Auto-discovery would now find a compiler but no headers. Only the explicit SDK is complete.
    (tmp_path / 'bin').symlink_to(sdk / 'bin', target_is_directory=True)
    monkeypatch.setenv('PPU_SDK', str(tmp_path))
    run(tmp_path, 'DG_JIT_USE_HGRTC', sdk=sdk)
    entries = [json.loads(p.read_text()) for p in (tmp_path / 'cache').glob('*/meta.json')]
    assert any(e['compiler'] == 'HGRTC' and f"--include-path={(sdk / 'include').resolve()}" in e['argv']
               for e in entries)


def worker():
    import torch
    import deep_gemm as dg

    torch.manual_seed(1115)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        assert dg.get_jit() is dg._C.get_jit()
        for i in range(2):
            a, b = [torch.randn((m, 512), device='cuda', dtype=torch.bfloat16)
                    for m in (64, 256)]
            out = torch.full((64, 256), 21, device='cuda', dtype=a.dtype)
            dg.set_compile_mode(1)
            dg.bf16_gemm_nt(a, b, out)
            assert torch.all(out == 21)
            dg.set_compile_mode(0)
            dg.bf16_gemm_nt(a, b, out)
            if os.getenv('DG_JIT_DRY_RUN') or os.getenv('HGGC_WARM_UP'):
                assert torch.all(out == 21)
            else:
                reference = a.float() @ b.float().T
                assert (out.float() - reference).norm() / reference.norm() < 0.005
    stream.synchronize()


@pytest.mark.parametrize('rtc', [False, True])
def test_bf16xfp32_compiler_selection(tmp_path, monkeypatch, rtc):
    import deep_gemm as dg
    import torch
    from test_gemm_bf16xfp32 import _make_case, _assert_accuracy

    if torch.cuda.get_device_capability() != (8, 9) or dg.get_num_sms() != 39:
        pytest.skip('packed router kernel requires PPU1.5 with 39 CUs')
    root = str(Path(dg.__file__).parent)
    try:
        with monkeypatch.context() as env:
            env.setenv('DG_JIT_CACHE_DIR', str(tmp_path))
            env.setenv('DG_JIT_USE_HGRTC', str(int(rtc)))
            dg._C.init(root)
            dg.get_jit()
            # Changing the environment after initialization must not change the lookup table.
            env.setenv('DG_JIT_USE_HGRTC', str(int(not rtc)))
            x, high, low, scale, refs = _make_case(8, 384, 7168)
            _assert_accuracy(dg.bf16xfp32_gemm_nt(x, high, low, scale, False), *refs)
            entry, = (tmp_path / 'cache').glob('bf16xfp32_gemm_cute_free*/meta.json')
            assert (json.loads(entry.read_text())['compiler'] == 'HGRTC') == rtc
            assert ('packed_dual_n' in entry.parent.name) != rtc
    finally:
        dg._C.init(root)


def test_mqa_compiler_selection(tmp_path):
    import torch

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip('requires a PPU1.5 device')
    # Check both numerical output and the scope of the SDK 2.2 workaround.
    for heads, expected_hgrtc in [(8, False), (64, True)]:
        root = tmp_path / str(heads)
        env = dict(os.environ, DG_JIT_CACHE_DIR=str(root), DG_JIT_USE_HGRTC='1')
        env.pop('HGGC_WARM_UP', None)
        env['DG_JIT_DRY_RUN'] = '0'
        spec = ('MqaLogits,data_type:fp8,seq_len_q:129,seq_len_kv:512,'
                f'num_heads:{heads},head_dim:64,compressed_logits:{int(heads == 8)}')
        subprocess.run([sys.executable, str(Path(__file__).with_name('run_deep_gemm.py')),
                        '--format', spec, '--require_supported'], env=env, check=True, timeout=240)
        compilers = [json.loads(p.read_text())['compiler']
                     for p in (root / 'cache').glob('attention_mqa_logits_fp8.*/meta.json')]
        assert len(compilers) == 1 and (compilers[0] == 'HGRTC') == expected_hgrtc


def test_device_switch():
    import torch
    import deep_gemm as dg

    if torch.cuda.device_count() < 2:
        pytest.skip('requires two visible PPUs')
    with torch.cuda.device(0):
        first = dg.get_jit()
        worker()
    with torch.cuda.device(1):
        assert dg.get_jit() is not first
        worker()
    with torch.cuda.device(0):
        assert dg.get_jit() is first
        worker()


if __name__ == '__main__':
    if sys.argv[1:] == ['--w4a8-reinit']:
        w4a8_reinit_worker()
        sys.exit(0)
    if sys.argv[1:2] == ['--reinit']:
        reinit_worker(sys.argv[2])
        sys.exit(0)
    if sys.argv[1:] == ['--concurrent']:
        concurrent_worker()
        sys.exit(0)
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        import deep_gemm as dg
        dg._C.init(str(Path(dg.__file__).parent), sys.argv[2])
    worker()
