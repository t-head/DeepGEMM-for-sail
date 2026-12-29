# Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
# SPDX-License-Identifier: MIT

import pytest
import torch
import deep_gemm as dg
from dense_gemm_case import check_add_norm, check_norm_graph_replay, check_rounded_residual


@pytest.mark.parametrize("m", [1, 17, 3364])
def test_contract(m):
    check_add_norm(m, 1024, 1024, with_bias=True)


def test_partial_tile_after_full_tiles():
    """Exercise the trailing row after a full 64-row tile."""
    check_add_norm(65, 1024, 1024, with_bias=True)


@pytest.mark.parametrize("m,offset", [(1, 0), (2, 0), (65, 0), (17, 1), (3364, 8)])
def test_normalize_rounded_residual(m, offset):
    check_rounded_residual(m, offset, with_bias=True)


def test_graph_replay_updates_inputs():
    check_norm_graph_replay(with_bias=True)


def test_reject_lazy_negative_bias():
    opts = dict(device="cuda", dtype=torch.bfloat16)
    a, b = torch.zeros(1, 1024, **opts), torch.zeros(1024, 1024, **opts)
    bias, gamma = torch.ones(1024, **opts), torch.ones(1024, **opts)
    with pytest.raises(RuntimeError, match="lazy negative"):
        dg.experimental.bf16_gemm_nt_with_bias_add_norm(
            a, b, torch._neg_view(bias), gamma, torch.zeros_like(a), torch.empty_like(a))
