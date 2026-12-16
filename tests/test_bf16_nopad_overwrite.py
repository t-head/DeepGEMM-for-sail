import itertools

import pytest
import torch

import deep_gemm


@pytest.fixture(autouse=True)
def m890_only():
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires M890")


def expert_ends(counts):
    return torch.tensor(list(itertools.accumulate(counts)), device="cuda", dtype=torch.int32)


@pytest.mark.parametrize("m,n", [(64, 64), (256, 256), (1152, 256), (512, 576)])
@pytest.mark.parametrize("counts", [[0, 3, 129, 0, 63, 1, 0], [0, 0, 0]])
def test_bf16_overwrite(m, n, counts):
    torch.manual_seed(244)
    rows = sum(counts)
    a = torch.randint(-4, 5, (rows, m), device="cuda").bfloat16()
    b = torch.randint(-4, 5, (rows, n), device="cuda").bfloat16()
    storage = torch.full((len(counts) * m * n + 16,), float("nan"),
                         device="cuda", dtype=torch.bfloat16)
    out = storage[8:-8].view(len(counts), m, n)
    ends = expert_ends(counts)
    deep_gemm.k_grouped_bf16_gemm_tn_nopad(a, b, out, ends)
    expected = torch.stack([
        (left.float().T @ right.float()).bfloat16()
        for left, right in zip(a.split(counts), b.split(counts), strict=True)
    ])
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert storage[:8].isnan().all() and storage[-8:].isnan().all()


def test_fp32_accumulation_and_invalid_output_mode():
    a = torch.ones((5, 64), device="cuda", dtype=torch.bfloat16)
    ends = expert_ends([3, 0, 2])
    c = torch.full((3, 64, 64), 2.0, device="cuda", dtype=torch.float32)
    out = torch.empty_like(c)
    deep_gemm.k_grouped_bf16_gemm_tn_nopad(a, a, out, ends, c)
    expected = torch.tensor([5, 2, 4], device="cuda").view(-1, 1, 1).expand_as(out)
    torch.testing.assert_close(out, expected.float(), rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="requires c=None"):
        deep_gemm.k_grouped_bf16_gemm_tn_nopad(a, a, out.bfloat16(), ends, c)
    with pytest.raises(RuntimeError, match="requires FP32 c and d"):
        deep_gemm.k_grouped_bf16_gemm_tn_nopad(a, a, out, ends)


def test_bf16_overwrite_graph_updates_expert_ends():
    x = torch.ones((130, 64), device="cuda", dtype=torch.bfloat16)
    ends = expert_ends([1, 0, 129])
    out = torch.empty((3, 64, 64), device="cuda", dtype=torch.bfloat16)
    deep_gemm.k_grouped_bf16_gemm_tn_nopad(x, x, out, ends)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        deep_gemm.k_grouped_bf16_gemm_tn_nopad(x, x, out, ends)
    for counts in ([0, 130, 0], [65, 64, 1]):
        ends.copy_(expert_ends(counts))
        graph.replay()
        expected = x.new_tensor(counts).view(-1, 1, 1).expand_as(out)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
