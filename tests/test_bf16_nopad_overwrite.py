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


@pytest.mark.parametrize("m,n", [(64, 64), (256, 256), (2560, 640)])
def test_fp32_accumulates_into_separate_expert_buffers(m, n):
    counts = [0, 3, 65, 0]
    a = torch.randint(-2, 3, (sum(counts), m), device="cuda").bfloat16()
    b = torch.randint(-2, 3, (sum(counts), n), device="cuda").bfloat16()
    storage = [
        torch.full((m * n + 64,), 10.25 + expert, device="cuda", dtype=torch.float32)
        for expert in range(len(counts))
    ]
    outputs = [item[32:-32].view(m, n) for item in storage]
    descriptor = outputs[0].expand(len(counts), m, n)
    ptrs = torch.tensor([item.data_ptr() for item in outputs], device="cuda", dtype=torch.int64)
    ends = expert_ends(counts)
    references = [
        10.25 + expert + 2 * (left.float().T @ right.float())
        for expert, (left, right) in enumerate(zip(a.split(counts), b.split(counts), strict=True))
    ]

    def accumulate():
        deep_gemm.k_grouped_bf16_gemm_tn_nopad(a, b, descriptor, ends, d_ptrs=ptrs)

    packed = torch.stack(outputs)
    for _ in range(2):
        accumulate()
        deep_gemm.k_grouped_bf16_gemm_tn_nopad(a, b, packed, ends, packed)
    torch.testing.assert_close(torch.stack(outputs), packed, rtol=0, atol=0)
    for expert, (output, ref, item) in enumerate(zip(outputs, references, storage, strict=True)):
        torch.testing.assert_close(output, ref, rtol=0, atol=0)
        assert bool((item[:32] == 10.25 + expert).all())
        assert bool((item[-32:] == 10.25 + expert).all())


def test_fp32_pointer_table_graph_with_changing_expert_ends():
    x = torch.ones((129, 64), device="cuda", dtype=torch.bfloat16)
    ends = expert_ends([1, 0, 128])
    outputs = [torch.full((64, 64), 0.25, device="cuda", dtype=torch.float32) for _ in range(3)]
    descriptor = outputs[0].expand(3, 64, 64)
    ptrs = torch.tensor([item.data_ptr() for item in outputs], device="cuda", dtype=torch.int64)
    deep_gemm.k_grouped_bf16_gemm_tn_nopad(x, x, descriptor, ends, d_ptrs=ptrs)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        deep_gemm.k_grouped_bf16_gemm_tn_nopad(x, x, descriptor, ends, d_ptrs=ptrs)
    for output in outputs:
        output.fill_(0.25)
    for counts in ([0, 129, 0], [65, 0, 64]):
        ends.copy_(expert_ends(counts))
        graph.replay()

    for output, expected in zip(outputs, [65.25, 129.25, 64.25], strict=True):
        torch.testing.assert_close(output, torch.full_like(output, expected), rtol=0, atol=0)


def test_invalid_fp32_pointer_table():
    x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
    descriptor = torch.empty((2, 64, 64), device="cuda", dtype=torch.float32)
    ends = expert_ends([32, 32])
    ptrs = torch.empty((2,), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="device int64 vector"):
        deep_gemm.k_grouped_bf16_gemm_tn_nopad(x, x, descriptor, ends, d_ptrs=ptrs)
    with pytest.raises(RuntimeError, match="shape descriptor and c=None"):
        deep_gemm.k_grouped_bf16_gemm_tn_nopad(x, x, descriptor, ends, descriptor, d_ptrs=ptrs.long())


def test_fp32_packed_tall_projection_accumulation():
    groups, m, n, capacity = 16, 2048, 640, 16 * 2048
    a = torch.ones((capacity, m), device="cuda", dtype=torch.bfloat16)
    b = torch.ones((capacity, n), device="cuda", dtype=torch.bfloat16)
    counts = [0, 3, 129, 1] + [0] * (groups - 4)
    ends = expert_ends(counts)
    initial = torch.arange(groups, device="cuda", dtype=torch.float32) + 0.25
    out = initial.view(-1, 1, 1).expand(groups, m, n).clone()

    for _ in range(2):
        deep_gemm.k_grouped_bf16_gemm_tn_nopad(a, b, out, ends, c=out)

    expected = initial + 2 * torch.tensor(counts, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(out, expected.view(-1, 1, 1).expand_as(out), rtol=0, atol=0)
