"""Exercise valid and malformed no-pad K device prefixes for check-in and pytest."""

import os
from pathlib import Path
import subprocess
import sys

import torch


WIDTH = 128
GROUPS = 3
CU_BUDGETS = {"one_tile": 8, "persistent": 1}
NONEMPTY_BAD_PREFIXES = {
    "negative": (-1, 4, 12),
    "decreasing": (7, 3, 12),
    "beyond_a": (4, 8, 13),
    "beyond_b": (4, 8, 13),
}
INVALID_PREFIX_KINDS = {
    "one_tile": (*NONEMPTY_BAD_PREFIXES, "final_zero"),
    "persistent": tuple(NONEMPTY_BAD_PREFIXES),
    "zero_capacity": ("alias", "copy"),
}
CUDA_TRAP_ERRORS = (
    "unspecified launch failure",
    "hggcerrorlaunchfailure",
    "device-side assert triggered",
)


def _operands(a_rows, b_rows):
    # Give both views physical backing for rows outside their logical capacities.
    # A missing capacity check should run rather than pass via a memory fault.
    def make_view(rows):
        if not rows:
            return torch.empty((0, WIDTH), dtype=torch.bfloat16, device="cuda")
        storage = torch.ones((20, WIDTH), dtype=torch.bfloat16, device="cuda")
        return storage[4:4 + rows]

    return make_view(a_rows), make_view(b_rows)


def _check_in_worker(schedule, kind, device=0, *, warm_up=False):
    import deep_gemm

    torch.cuda.set_device(int(device))
    if schedule in CU_BUDGETS:
        # BM=BN=64 gives 3*2*2=12 output tiles at this geometry. The
        # one-tile cutoff is twice the selected CU count (16 or 2).
        budget = CU_BUDGETS[schedule]
        deep_gemm.set_num_sms(budget)
        if deep_gemm.get_num_sms() != budget:
            raise AssertionError(f"Could not select {budget} CUs for {schedule}")

    zero_capacity = schedule == "zero_capacity"
    separate_c = zero_capacity and kind == "copy"
    empty_control = zero_capacity or kind == "final_zero"
    if zero_capacity:
        a_rows = b_rows = 0
    else:
        a_rows = 16 if kind == "beyond_b" else 12
        b_rows = 12 if kind == "beyond_b" else 16
    a, b = _operands(a_rows, b_rows)
    good_prefix = (0, 0, 0) if empty_control else (4, 8, 12)
    good = torch.tensor(good_prefix, dtype=torch.int32, device="cuda")
    initial = torch.full((GROUPS, WIDTH, WIDTH), 2, dtype=torch.float32, device="cuda")
    if empty_control:
        payloads = torch.tensor([-0x80000000, 0x7FC12345], dtype=torch.int32, device="cuda")
        initial.view(torch.int32).flatten()[:2].copy_(payloads)
    output = torch.full_like(initial, float("nan")) if separate_c else initial.clone()
    c = initial if separate_c else output

    def launch(ends):
        deep_gemm.k_grouped_bf16_gemm_tn_nopad(a, b, output, ends, c)

    launch(good)
    if warm_up:
        return
    torch.cuda.synchronize()
    expected = initial if empty_control else torch.full_like(initial, 6)
    if not torch.equal(output.view(torch.int32), expected.view(torch.int32)):
        raise AssertionError(f"Positive control failed for {schedule}/{kind}")
    print("valid prefix synchronized", flush=True)

    bad_prefix = (0, 1, 0) if empty_control else NONEMPTY_BAD_PREFIXES[kind]
    launch(torch.tensor(bad_prefix, dtype=torch.int32, device="cuda"))
    print("invalid prefix enqueued", flush=True)
    try:
        torch.cuda.synchronize()
    except RuntimeError as error:
        primary_error = str(error).partition("\n")[0].lower()
        if not any(marker in primary_error for marker in CUDA_TRAP_ERRORS):
            raise AssertionError(f"Unexpected synchronization failure for {bad_prefix}: {error}") from error
        print(f"invalid prefix trapped at synchronize: {error}", flush=True)
        # The device trap poisons this worker's context. End the worker after
        # checking the asynchronous error so the test stays scoped to validation.
        os._exit(0)
    else:
        raise AssertionError(f"Invalid {schedule}/{kind} prefix {bad_prefix} was accepted")


def run_invalid_prefix_check(schedule, kind, *, warm_up=False):
    if kind not in INVALID_PREFIX_KINDS.get(schedule, ()):
        raise ValueError(f"Unknown K-grouped invalid prefix case {schedule}/{kind}")
    device = torch.cuda.current_device()
    if warm_up:
        import deep_gemm

        # Check-in compile workers are reused, so restore their CU budget.
        budget = deep_gemm.get_num_sms()
        try:
            _check_in_worker(schedule, kind, device, warm_up=True)
        finally:
            deep_gemm.set_num_sms(budget)
        return

    # A device trap poisons the worker's CUDA context. Each case owns a fresh one.
    env = os.environ.copy()
    for variable in ("HGGC_WARM_UP", "CUDA_LAUNCH_BLOCKING", "HGGC_LAUNCH_BLOCKING"):
        env.pop(variable, None)
    worker = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), schedule, kind, str(device)],
        env=env, capture_output=True, text=True, timeout=600,
    )
    markers = ("valid prefix synchronized", "invalid prefix enqueued", "invalid prefix trapped at synchronize:")
    if worker.returncode != 0 or not all(marker in worker.stdout for marker in markers):
        raise AssertionError(
            f"{schedule}/{kind} failed with worker exit code {worker.returncode}\n{worker.stdout}{worker.stderr}"
        )
    print(f"{schedule}/{kind} trapped at synchronize and the worker exited normally", flush=True)


if __name__ == "__main__":
    _check_in_worker(*sys.argv[1:])
