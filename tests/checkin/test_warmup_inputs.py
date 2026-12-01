"""Checkin input-layout and process-lifetime regression checks."""
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_checkin


class CheckinProcessTests(unittest.TestCase):
    def test_collective_field_whitespace_matches_case_parser(self):
        for world in (1, 2, 4, 8):
            for field in (f' tp:{world}', f'\ttp: {world} '):
                spec = f'GemmReduceScatter,data_type:bf16,m:32,n:256,k:768,{field}, rank: 0 '
                self.assertEqual(run_checkin.gemm_rs_world(spec), world)
                expanded = run_checkin.compile_cases([spec])
                self.assertEqual(len(expanded), world)
                self.assertEqual({row.rsplit('rank:', 1)[1] for row in expanded},
                                 {str(rank) for rank in range(world)})
        with self.assertRaises(ValueError):
            run_checkin.gemm_rs_world('GemmReduceScatter,m:32,n:256,k:768, tp:16')

    def test_compile_expands_ranks_and_deduplicates_dump_aliases(self):
        spec = 'GemmReduceScatter,data_type:bf16,m:32,n:256,k:768,tp:4,rank:2'
        result = run_checkin.compile_cases([spec, spec.replace('rank:2', 'rank:0')])
        self.assertEqual(len(result), 4)
        self.assertEqual({line.rsplit('rank:', 1)[1] for line in result}, {'0', '1', '2', '3'})

    def test_collective_cases_share_one_launcher_per_tp(self):
        cases = [f'GemmReduceScatter,data_type:bf16,m:32,n:256,k:768,tp:{tp},rank:0'
                 for tp in (2, 4, 2)]
        calls = []
        def runner(index, spec, phase, log_dir, timeout):
            calls.append((phase, spec))
            return run_checkin.Result(index, spec, phase, 0, '', Path(log_dir) / 'unused.log')
        with tempfile.TemporaryDirectory() as directory:
            results = run_checkin.execute(cases, 2, directory, 10, 'run', runner)
            self.assertEqual(len(results), 2)
            self.assertEqual(len((Path(directory) / 'gemm-rs-tp2.list').read_text().splitlines()), 2)
        self.assertTrue(all(phase == 'script' for phase, _ in calls))
        self.assertIn('--nproc-per-node=2', calls[0][1])
        self.assertIn('--nproc-per-node=4', calls[1][1])

    def test_compile_failure_does_not_launch_collectives(self):
        phases = []
        def runner(index, spec, phase, log_dir, timeout):
            phases.append(phase)
            return run_checkin.Result(index, spec, phase, 0, 'compile failed', Path(log_dir) / 'unused.log')
        with tempfile.TemporaryDirectory() as directory:
            result = run_checkin.execute(['GemmReduceScatter,data_type:bf16,m:32,n:256,k:768,tp:2'],
                                        2, directory, 10, 'all', runner)
        self.assertEqual(len(result), 2)
        self.assertEqual(phases, ['compile', 'compile'])

    @unittest.skipUnless(os.name == 'posix', 'checkin uses POSIX process groups')
    def test_timeout_reaps_rank_in_a_separate_session(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_file = Path(directory) / 'rank.pid'
            rank = ('import os,signal,time;from pathlib import Path;'
                    'signal.signal(signal.SIGTERM,signal.SIG_IGN);'
                    f'Path({str(pid_file)!r}).write_text(str(os.getpid()));time.sleep(60)')
            launcher = ('import subprocess,sys,time;'
                        f'subprocess.Popen([sys.executable,"-c",{rank!r}],start_new_session=True);time.sleep(60)')
            try:
                result = run_checkin.run_case(1, '-c ' + shlex.quote(launcher), 'script', directory, 1)
                self.assertIn('Timeout', result.error)
                self.assertTrue(pid_file.exists())
                pid = int(pid_file.read_text())
                state = subprocess.run(['ps', '-p', str(pid), '-o', 'stat='],
                                       text=True, capture_output=True).stdout.strip()
                self.assertTrue(not state or state.startswith('Z'), f'orphaned rank {pid}: {state}')
            finally:
                if pid_file.exists():
                    try:
                        os.killpg(int(pid_file.read_text()), signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    @unittest.skipUnless(sys.platform == 'linux', 'ownership tracking uses Linux procfs')
    def test_timeout_reaps_rank_started_by_terminating_launcher(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_file = Path(directory) / 'late-rank.pid'
            rank = 'import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)'
            launcher = f'''import signal,subprocess,sys,time
from pathlib import Path
def stop(signum, frame):
    child = subprocess.Popen([sys.executable, '-c', {rank!r}, {str(pid_file)!r}], start_new_session=True)
    Path({str(pid_file)!r}).write_text(str(child.pid))
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
while True: time.sleep(.01)
'''
            other = run_checkin._start_process([sys.executable, '-c', 'import time;time.sleep(60)'], env=os.environ)
            try:
                result = run_checkin.run_case(1, '-c ' + shlex.quote(launcher), 'script', directory, 1)
                self.assertIn('Timeout', result.error)
                self.assertTrue(pid_file.exists())
                pid = int(pid_file.read_text())
                state = subprocess.run(['ps', '-p', str(pid), '-o', 'stat='],
                                       text=True, capture_output=True).stdout.strip()
                self.assertTrue(not state or state.startswith('Z'), f'orphaned late rank {pid}: {state}')
                self.assertIsNone(other.poll(), 'cleanup signalled an independently owned launch')
            finally:
                run_checkin._stop_process(other)
                if pid_file.exists():
                    pid = int(pid_file.read_text())
                    command = Path(f'/proc/{pid}/cmdline')
                    if command.exists() and str(pid_file).encode() in command.read_bytes():
                        try:
                            os.killpg(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass


class WarmupInputsTests(unittest.TestCase):
    def test_w4_layout_matches_real_quantization_without_reference_allocation(self):
        import torch
        import utils

        y = torch.randn((2, 64, 128), dtype=torch.bfloat16, device='cuda')
        for mode in ('w4a16', 'w4fa16', 'w4fa16_mma', 'w4fa8_mma'):
            with self.subTest(mode=mode), mock.patch.dict(os.environ, HGGC_WARM_UP=''):
                real = utils.prepare_w4_weights(y, 32, mode)
                # Runtime treats every nonempty value, including "0", as true.
                for flag in ('1', '0'):
                    with mock.patch.dict(os.environ, HGGC_WARM_UP=flag), \
                            mock.patch.object(utils, 'quant_w4', side_effect=AssertionError('quantized during warmup')):
                        warm = utils.prepare_w4_weights(y, 32, mode)
                    self.assertIs(warm[0], y)
                    for actual, expected in zip(warm[1:3], real[1:3]):
                        self.assertEqual((actual.shape, actual.stride(), actual.dtype, actual.device),
                                         (expected.shape, expected.stride(), expected.dtype, expected.device))
                    self.assertEqual(warm[3], 1.0)

    def test_disable_accuracy_alone_keeps_real_quantization(self):
        import torch
        import utils

        y = torch.randn((1, 64, 128), dtype=torch.bfloat16, device='cuda')
        previous = utils.get_acc_check()
        try:
            utils.set_acc_check(False)
            with mock.patch.dict(os.environ, HGGC_WARM_UP=''), \
                    mock.patch.object(utils, 'quant_w4', wraps=utils.quant_w4) as quantize:
                result = utils.prepare_w4_weights(y, 32, 'w4fa16')
                quantize.assert_called_once()
                self.assertIsNot(result[0], y)
        finally:
            utils.set_acc_check(previous)


if __name__ == '__main__':
    unittest.main()
