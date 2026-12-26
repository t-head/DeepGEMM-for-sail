# Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
# SPDX-License-Identifier: MIT

import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import check_add_norm, check_norm_graph_replay, check_rounded_residual


@pytest.mark.parametrize("m", [1, 17, 3364])
def test_contract(m):
    check_add_norm(m, 1024, 2816)


def test_partial_tile_after_full_tiles():
    """Exercise the trailing row after a full 64-row tile."""
    check_add_norm(65, 1024, 2816)


@pytest.mark.parametrize("m,offset", [(1, 0), (2, 0), (65, 0), (17, 1), (3364, 8)])
def test_normalize_rounded_residual(m, offset):
    check_rounded_residual(m, offset, with_bias=False)


def test_graph_replay_updates_inputs():
    check_norm_graph_replay(with_bias=False)


@pytest.mark.parametrize("index", range(5))
def test_reject_lazy_negative_views(index):
    """Raw device loads and stores cannot apply a lazy sign bit."""
    shapes = [(1, 2816), (1024, 2816), (1024,), (1, 1024), (1, 1024)]
    args = [torch.ones(shape, device="cuda", dtype=torch.bfloat16) for shape in shapes]
    args[index] = torch._neg_view(args[index])
    with pytest.raises(RuntimeError, match="lazy negative"):
        dg.experimental.bf16_gemm_nt_with_add_norm(*args)


def test_norm_compile_only_preserves_versions():
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a, b = torch.ones(1, 2816, **opts), torch.ones(1024, 2816, **opts)
    gamma = torch.ones(1024, **opts)
    residual, out = torch.zeros(1, 1024, **opts), torch.zeros(1, 1024, **opts)
    versions = residual._version, out._version
    mode = dg.get_compile_mode()
    try:
        dg.set_compile_mode(1)
        dg.experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, out)
    finally:
        dg.set_compile_mode(mode)
    assert (residual._version, out._version) == versions
    assert not residual.count_nonzero() and not out.count_nonzero()
