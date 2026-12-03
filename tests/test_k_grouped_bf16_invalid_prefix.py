"""Check asynchronous rejection of malformed no-pad K device prefixes."""

import sys

import pytest
import torch

from k_grouped_bf16_invalid_prefix import CU_BUDGETS, NONEMPTY_BAD_PREFIXES, _check_in_worker, run_invalid_prefix_check


def _require_trap(schedule, kind):
    if not torch.cuda.is_available():
        pytest.skip("Requires a visible Zhenwu M890P device")
    from run_deep_gemm import device_version_supported
    supported, reason = device_version_supported({"gemm_type": "KGroupedContiguous", "data_type": torch.bfloat16})
    if not supported:
        pytest.skip(reason)
    run_invalid_prefix_check(schedule, kind)


@pytest.mark.parametrize("schedule", CU_BUDGETS)
@pytest.mark.parametrize("kind", NONEMPTY_BAD_PREFIXES)
def test_compact_k_rejects_invalid_nonempty_prefix(schedule, kind):
    _require_trap(schedule, kind)


@pytest.mark.parametrize("kind", ("alias", "copy"))
def test_compact_k_rejects_invalid_zero_capacity_prefix(kind):
    _require_trap("zero_capacity", kind)


def test_compact_k_checks_interior_prefix_in_aliased_one_tile_noop():
    _require_trap("one_tile", "final_zero")


if __name__ == "__main__":
    _check_in_worker(*sys.argv[1:])
