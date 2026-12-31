"""Compile a functional caselist in isolated workers, then check accuracy serially.

This entry point deliberately has no Torch/PPU dependency: --list and scheduling
unit tests can run on a CPU host. Each worker owns one reusable child process.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
from pathlib import Path
import re
import select
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITES = {'ZW-810E': 'checkin_810e.list', 'ZW-M890P': 'checkin_890p.list'}
BF16XFP32_CHECKIN = (
    '-P -m pytest -q -s --disable-warnings -x tests/test_gemm_bf16xfp32.py '
    '-k "signature or replay_parser or replay_requires_metadata or automatic_registration or rejects_invalid_inputs or rejects_zero_dimensions or 810e_even_n"'
)
FP8_CUTE_FREE_CHECKIN = (
    '-P -m pytest -q -s --disable-warnings -x tests/test_fp8_cute_free_restricted_sm.py'
)
SCRIPT_SUITES = {
    'ZW-810E': [
        '-m pytest -q -s --disable-warnings -x tests/test_cold_graph_capture.py -k bf16',
        BF16XFP32_CHECKIN,
    ],
    'ZW-M890P': [
        'tests/test_dense_prefetch_dispatch.py',
        '-m pytest -q -s --disable-warnings -x tests/test_cold_graph_capture.py',
        '-P -m pytest -q -s --disable-warnings -x tests/test_core.py::test_bf16_dense_launches '
        'tests/test_bf16_dense_bias.py::TestBiasLaunches',
        ('-P -m pytest -q -s --disable-warnings -x '
         'tests/test_core.py::test_bf16_buffered_launches '
         'tests/test_core.py::test_bf16_buffered_offsets '
         'tests/test_core.py::test_bf16_small_k_launches '
         'tests/test_bf16_dense_bias.py::test_inference_output '
         'tests/test_bf16_buffered_output.py::test_buffered_general_shapes[4097-4352-4096]'),
        BF16XFP32_CHECKIN,
        FP8_CUTE_FREE_CHECKIN,
    ],
    'ZW-M890P-MegaMoE': [
        '-m pytest -q -s --disable-warnings -x -k smoke tests/test_mega_moe.py',
        '-m pytest -q -s --disable-warnings -x '
        'tests/test_mega_gate.py::test_mega_gate_scoring_modes '
        'tests/test_mega_gate.py::test_mega_gate_sigmoid_infinite_logits '
        'tests/test_mega_gate.py::test_mega_gate_sigmoid_routing_controls '
        'tests/test_mega_gate.py::test_mega_gate_softmax_routing_controls '
        'tests/test_mega_gate.py::test_mega_gate_sigmoid_partial_scores '
        'tests/test_mega_gate.py::test_mega_gate_api_contract',
    ],
    'ZW-M890P-GemmAG': [
        f'-m torch.distributed.run --standalone --nproc-per-node={tp} '
        f'tests/test_all_gather_gemm.py --smoke --output results/gemm_ag_tp{tp}.json'
        for tp in (2, 4, 8)
    ],
    'ZW-M890P-GemmRS': [
        f'-m torch.distributed.run --standalone --nproc-per-node={tp} tests/test_gemm_comm.py --smoke'
        for tp in (1, 2, 4, 8)
    ],
    'ZW-M890P-GemmKV': [
        f'-m torch.distributed.run --standalone --nproc-per-node={tp} tests/test_gemm_kv.py'
        for tp in (1, 2, 4, 8)
    ],
}
_worker_context = threading.local()


def gemm_rs_smoke_cases(world, num_sms=None):
    if num_sms is None:
        from deep_gemm import get_num_sms
        num_sms = get_num_sms()
    cases = []
    for dtype, quant, m, n, k, tile in (
        ('fp8', 'block', world, 48, 640, None),
        ('fp8', 'channel', 2 * world, 80, 96, None),
        ('bf16', 'non_quantized', 3 * world, 144, 128, None),
        ('fp8', 'block', 13 * world, 272, 768,
         (32, 128, 128, 16, 32, 2) if world == 1 else (32, 192, 128, 16, 48, 2)),
        ('fp8', 'channel', 1024, 4096, 768, (64, 64, 128, 32, 32, 3)),
        ('bf16', 'non_quantized', 1024, 4096, 768, (64, 64, 128, 32, 32, 3)),
    ):
        spec = (f'GemmReduceScatter,data_type:{dtype},quant_type:{quant},m:{m},n:{n},k:{k},'
                f'tp:{world},rank:0')
        config = ',configs:[' + ','.join(map(str, (num_sms, *tile))) + ']' if tile else ''
        cases.append(spec + config)
        if dtype == 'bf16':
            cases.append(spec + (config if world > 1 else '') + ',layout:nn')
    return cases


KV_OPS = ('GemmAllGather', 'ReduceScatterGemm')


def gemm_comm_world(spec):
    if spec.partition(',')[0] not in ('GemmReduceScatter', 'AllGatherGemm', *KV_OPS):
        return None
    match = re.search(r'(?:^|,)\s*tp:\s*(1|2|4|8)\s*(?:,|$)', spec)
    if match is None or (match[1] == '1' and spec.startswith('AllGatherGemm,')):
        raise ValueError('GEMM communication requires tp:1, 2, 4 or 8 (AllGatherGemm requires tp:2, 4 or 8)')
    return int(match[1])


def compile_cases(cases):
    expanded = []
    for spec in cases:
        if spec.partition(',')[0] in ('AllGatherGemm', *KV_OPS):
            continue  # Needs distributed compilation with live peer mappings.
        world = gemm_comm_world(spec)
        if world is None:
            expanded.append(spec)
            continue
        spec = re.sub(r',\s*rank:\s*\d+\s*(?=,|$)', '', spec)
        expanded.extend(f'{spec},rank:{rank}' for rank in range(world))
    # Repeated model aliases and rank dumps use the same compiler/cache entry.
    return list(dict.fromkeys(expanded))


_PROCESS_TOKEN = '_DEEPGEMM_CHECKIN_PROCESS_TOKEN'


def _start_process(command, *, env, **kwargs):
    # Session IDs and parent IDs can change when elastic workers restart.
    # A distinct inherited token keeps each concurrent launch independently owned.
    token = uuid.uuid4().hex
    process = subprocess.Popen(command, env={**env, _PROCESS_TOKEN: token},
                               start_new_session=True, **kwargs)
    process._checkin_token = token
    return process


def _process_tree(pid, token, known=()):
    rows = subprocess.check_output(['ps', '-e', '-o', 'pid=,ppid=,pgid=,stat='], text=True)
    processes = {int(p): (int(parent), int(group), state) for p, parent, group, state in
                 (line.split() for line in rows.splitlines())}
    descendants = {pid, *known}
    marker = f'{_PROCESS_TOKEN}={token}'.encode()
    for child in processes:
        try:
            if marker in Path(f'/proc/{child}/environ').read_bytes().split(b'\0'):
                descendants.add(child)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    while True:
        children = {p for p, (parent, _, _) in processes.items() if parent in descendants}
        if children <= descendants:
            return {p: processes[p] for p in descendants if p in processes}
        descendants.update(children)


def _stop_process(process):
    # Rescan token ownership after the launcher is reaped as well: late ranks
    # retain it even if they start a new session and are adopted elsewhere.
    token = process._checkin_token
    descendants = {}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        deadline = time.monotonic() + (2 if sig == signal.SIGTERM else 5)
        signalled = set()
        while True:
            descendants = _process_tree(process.pid, token, descendants)
            alive = {pid: info for pid, info in descendants.items() if not info[2].startswith('Z')}
            if not alive:
                process.wait()
                return
            groups = {group for _, group, _ in alive.values()} - {os.getpgrp()}
            for group in groups:
                if sig == signal.SIGTERM and group in signalled:
                    continue
                try:
                    os.killpg(group, sig)
                except ProcessLookupError:
                    pass
                signalled.add(group)
            process.poll()
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    raise RuntimeError(f'worker processes did not exit: {sorted(alive)}')


@dataclass
class Result:
    index: int
    spec: str
    phase: str
    elapsed: float
    error: str
    log: Path


class Worker:
    """One process per compiler worker, or one for the serial accuracy phase."""

    def __init__(self, phase, log_dir):
        self.phase = phase
        self.log_dir = Path(log_dir)
        self.process = None
        self.response_fd = None

    def start(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.setdefault('OMP_NUM_THREADS', '1')
        if self.phase == 'compile':
            env['HGGC_WARM_UP'] = '1'
        else:
            env.pop('HGGC_WARM_UP', None)
        response_fd, child_fd = os.pipe()
        try:
            with (self.log_dir / f'worker-{self.phase}-{threading.get_ident()}.log').open('a') as log:
                self.process = _start_process(
                    [sys.executable, str(REPO_ROOT / 'tests/checkin/checkin_worker.py'),
                     '--result-fd', str(child_fd)], cwd=REPO_ROOT, env=env,
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=(child_fd,))
            self.response_fd = response_fd
        except BaseException:
            os.close(response_fd)
            raise
        finally:
            os.close(child_fd)

    def close(self, kill=False):
        process = self.process
        if process is not None:
            if not kill:
                try:
                    process.stdin.close()
                    process.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    kill = True
            if kill:
                _stop_process(process)
                try:
                    process.stdin.close()
                except OSError:
                    pass
            self.process = None
        if self.response_fd is not None:
            os.close(self.response_fd)
            self.response_fd = None

    def run(self, index, spec, phase, log_dir, timeout):
        assert phase == self.phase
        log = Path(log_dir) / f'{phase}-{index:04d}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        log.touch()
        start = time.monotonic()
        error = ''
        try:
            if self.process is None:
                self.start()
            request = dict(index=index, spec=spec, log=str(log.resolve()))
            self.process.stdin.write((json.dumps(request) + '\n').encode())
            self.process.stdin.flush()
            response = b''
            while not response.endswith(b'\n'):
                remaining = timeout - (time.monotonic() - start)
                if remaining <= 0 or not select.select([self.response_fd], [], [], remaining)[0]:
                    raise TimeoutError(f'Timeout after {timeout}s')
                chunk = os.read(self.response_fd, 4096)
                if not chunk:
                    raise RuntimeError('Worker exited before reporting a result; see worker log')
                response += chunk
            result = json.loads(response)
            if result['index'] != index:
                raise RuntimeError('Worker returned the wrong case index')
            error = result['error']
        except (OSError, ValueError, KeyError, RuntimeError, TimeoutError) as exc:
            error = str(exc)
            self.close(kill=True)
            with log.open('a') as output:
                output.write(f'\nWorker error: {error}\n')
        return Result(index, spec, phase, time.monotonic() - start, error, log)


def load_cases(path, stack=()):
    path = Path(path).resolve()
    if path in stack:
        raise ValueError(f'Recursive caselist include: {path}')
    cases = []
    for number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.endswith('.list'):
            cases.extend(load_cases(path.parent / line, (*stack, path)))
        elif re.fullmatch(r'\w+,\w+:.+', line):
            cases.append(line)
        else:
            raise ValueError(f'{path}:{number}: expected a DeepGEMM case specification')
    if not cases:
        raise ValueError(f'Empty caselist: {path}')
    return cases


def run_case(index, spec, phase, log_dir, timeout, base_env=None):
    worker = getattr(_worker_context, 'worker', None)
    if worker is not None and base_env is None and phase != 'script':
        return worker.run(index, spec, phase, log_dir, timeout)
    env = dict(os.environ if base_env is None else base_env)
    env.setdefault('OMP_NUM_THREADS', '1')
    if phase == 'compile':
        env['HGGC_WARM_UP'] = '1'
    else:
        # A nonempty string, including "0", enables warm-up in both runtimes.
        env.pop('HGGC_WARM_UP', None)
    command = ([sys.executable, *shlex.split(spec)] if phase == 'script' else
               [sys.executable, str(REPO_ROOT / 'tests/run_deep_gemm.py'),
                '--format', spec, '--require_supported'])
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f'{phase}-{index:04d}.log'
    start = time.monotonic()
    error = ''
    with log.open('w') as output:
        try:
            process = _start_process(command, cwd=REPO_ROOT, env=env,
                                     stdout=output, stderr=subprocess.STDOUT)
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _stop_process(process)
                error = f'Timeout after {timeout}s'
            else:
                if code:
                    error = f'Exit code {code}'
        except OSError as exc:
            error = str(exc)
    return Result(index, spec, phase, time.monotonic() - start, error, log)


def execute(cases, workers, log_dir, timeout, phase='all', runner=run_case):
    results = []
    # Share a process group across cases with the same operation and TP.
    collectives = {}
    local_cases = []
    for spec in cases:
        world = gemm_comm_world(spec)
        if world is None:
            local_cases.append(spec)
            continue
        op = spec.split(',', 1)[0]
        if op in ('AllGatherGemm', *KV_OPS):
            spec = re.sub(r',\s*rank:\s*\d+\s*(?=,|$)', '', spec)
        collectives.setdefault((op, world), []).append(spec)

    def run_collectives(stage):
        for (op, world), specs in collectives.items():
            ag = op == 'AllGatherGemm'
            if stage == 'compile' and op == 'GemmReduceScatter':
                continue  # RS can precompile each rank in the worker pool.
            name = f'gemm-ag-tp{world}-{stage}' if ag else f'gemm-rs-tp{world}'
            if op in KV_OPS:
                name = f'{op}-tp{world}-{stage}'
            path = Path(log_dir).resolve() / f'{name}.list'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('\n'.join(dict.fromkeys(specs)) + '\n')
            script = 'test_all_gather_gemm.py' if ag else 'test_gemm_comm.py'
            if op in KV_OPS:
                script = 'test_gemm_kv.py'
            command = (f'-m torch.distributed.run --standalone --nproc-per-node={world} '
                       f'tests/{script} --caselist {shlex.quote(str(path))}')
            if ag:
                command += f' --output {shlex.quote(str(path.with_suffix(".json")))}'
            if stage == 'compile':
                command += ' --compile-only'
            result = runner(len(results) + 1, command, 'script', log_dir, timeout)
            results.append(result)
            print(f'{op} {stage} TP{world}: {result.error or "OK"}', flush=True)
            if result.error:
                break

    if phase in ('all', 'compile'):
        phase_start = time.monotonic()
        compiler_workers = []

        def install_worker():
            worker = Worker('compile', log_dir)
            compiler_workers.append(worker)
            _worker_context.worker = worker

        try:
            with ThreadPoolExecutor(max_workers=workers, initializer=install_worker) as pool:
                planned = compile_cases(cases)
                pending = [pool.submit(runner, i, spec, 'compile', log_dir, timeout)
                           for i, spec in enumerate(planned, 1)]
                for future in as_completed(pending):
                    result = future.result()
                    results.append(result)
                    print(f'Compile [{result.index}/{len(planned)}]: {result.error or "OK"}', flush=True)
        finally:
            for worker in compiler_workers:
                worker.close()
        run_collectives('compile')
        print(f'Compile wall time: {time.monotonic() - phase_start:.3f}s', flush=True)
        if any(result.error for result in results):
            print('Compilation incomplete; accuracy phase was not started.', flush=True)
            return results
    if phase in ('all', 'run'):
        phase_start = time.monotonic()
        previous = getattr(_worker_context, 'worker', None)
        worker = Worker('run', log_dir)
        _worker_context.worker = worker
        try:
            for i, spec in enumerate(local_cases, 1):
                result = runner(i, spec, 'run', log_dir, timeout)
                results.append(result)
                print(f'Accuracy [{i}/{len(local_cases)}]: {result.error or "OK"}', flush=True)
        finally:
            worker.close()
            _worker_context.worker = previous
        run_collectives('run')
        print(f'Run wall time: {time.monotonic() - phase_start:.3f}s', flush=True)
    return results


def execute_scripts(specs, log_dir, timeout):
    results = []
    for i, spec in enumerate(specs, 1):
        result = run_case(i, spec, 'script', log_dir, timeout)
        results.append(result)
        print(f'Script [{i}/{len(specs)}]: {result.error or "OK"}', flush=True)
        if result.error:
            print(result.log.read_text(errors='replace')[-12000:], flush=True)
    return results


def write_report(results, path):
    failed = sum(bool(result.error) for result in results)
    suite = ET.Element('testsuite', name='DeepGEMM checkin', tests=str(len(results)),
                       failures=str(failed), errors='0', skipped='0',
                       time=f'{sum(result.elapsed for result in results):.6f}')
    for result in sorted(results, key=lambda r: ({'compile': 0, 'run': 1, 'script': 2}[r.phase], r.index)):
        case = ET.SubElement(suite, 'testcase', name=f'{result.phase} [{result.index}]: {result.spec}',
                             classname=f'DeepGEMM.{result.phase}', time=f'{result.elapsed:.6f}')
        if result.error:
            failure = ET.SubElement(case, 'failure', message=result.error)
            # Keep XML bounded; the full compiler/UT output is retained in the log.
            with result.log.open('rb') as log:
                log.seek(0, 2)
                log.seek(max(0, log.tell() - 12000))
                failure.text = log.read().decode('utf-8', errors='replace')
            error_log = failure.text if failure.text.strip() else result.error
            ET.SubElement(case, 'system-err').text = error_log
        ET.SubElement(case, 'system-out').text = f'Full log: {result.log}'
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # XML 1.0 cannot represent control characters emitted by some compilers.
    xml = ET.tostring(suite, encoding='unicode')
    xml = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', xml)
    path.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + xml, encoding='utf-8')


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--suite', choices=sorted(SUITES.keys() | SCRIPT_SUITES.keys()))
    source.add_argument('--caselist', type=Path)
    parser.add_argument('--compile-workers', type=positive_int, default=16)
    parser.add_argument('--timeout', type=positive_int, default=1200, help='Per-case, per-phase timeout in seconds')
    parser.add_argument('--phase', choices=('all', 'compile', 'run'), default='all')
    parser.add_argument('--output-xml', type=Path, default=Path('test-results.xml'))
    parser.add_argument('--log-dir', type=Path, default=Path('checkin-logs'))
    parser.add_argument('--list', action='store_true', help='Print the selected cases without importing Torch')
    args = parser.parse_args(argv)
    if args.suite in SCRIPT_SUITES and args.suite not in SUITES:
        gemm_rs = args.suite == 'ZW-M890P-GemmRS'
        gemm_ag = args.suite == 'ZW-M890P-GemmAG'
        gemm_kv = args.suite == 'ZW-M890P-GemmKV'
        if args.phase == 'compile' and not (gemm_rs or gemm_ag or gemm_kv):
            parser.error('Script suites run compilation and correctness together; use --phase all or run')
        cases = SCRIPT_SUITES[args.suite]
        if gemm_kv and args.phase == 'compile':
            cases = [spec + ' --compile-only' for spec in cases]
        if gemm_ag and args.phase == 'compile':
            cases = [spec.replace('--smoke', '--smoke --compile-only').replace('gemm_ag_tp', 'gemm_ag_compile_tp')
                     for spec in cases]
        elif gemm_ag:
            cases = ['-m torch.distributed.run --standalone --nproc-per-node=2 tests/test_all_gather_gemm.py '
                     '--check-mismatch --output results/gemm_ag_mismatch.json', *cases]
        if args.list:
            print('\n'.join(f'{i}: {sys.executable} {spec}' for i, spec in enumerate(cases, 1)))
            return 0
        results = []
        if gemm_rs and args.phase in ('all', 'compile'):
            warmup = [spec for tp in (2, 4, 8) for spec in gemm_rs_smoke_cases(tp)]
            results = execute(warmup, args.compile_workers, args.log_dir.resolve(), args.timeout, 'compile')
        if (gemm_ag or gemm_kv or args.phase != 'compile') and not any(result.error for result in results):
            results.extend(execute_scripts(cases, args.log_dir.resolve(), args.timeout))
        write_report(results, args.output_xml)
        return int(any(result.error for result in results))
    path = REPO_ROOT / 'tests/checkin' / SUITES[args.suite] if args.suite else args.caselist
    try:
        cases = load_cases(path)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.list:
        for i, spec in enumerate(cases, 1):
            print(f'{i}: {spec}')
        return 0
    results = execute(cases, args.compile_workers, args.log_dir.resolve(), args.timeout, args.phase)
    if args.phase != 'compile' and not any(result.error for result in results):
        results.extend(execute_scripts(SCRIPT_SUITES.get(args.suite, ()),
                                       args.log_dir.resolve(), args.timeout))
    write_report(results, args.output_xml)
    failed = sum(bool(result.error) for result in results)
    print(f'Phase={args.phase}, cases={len(cases)}, phase results={len(results)}, failures={failed}')
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
