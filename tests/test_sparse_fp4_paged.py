"""Paged sparse FP4 contracts for both calibrated pipeline depths."""
import torch
import deep_gemm

from utils import (cast_back_from_fp4, decode_sparse_metadata, get_arch_version,
                   make_sparse_kv_block_indices, ref_paged_sparse_metadata,
                   verify_paged_sparse_metadata)


def test_sparse_fp4_paged(check_accuracy=True):
    if get_arch_version() != 89:
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261207)
    block, capacity, requests = 8, 2048, 8

    def scales(n):
        values = torch.randint(122, 130, (n, 4), device='cuda', dtype=torch.int32)
        return values[:, 0] | (values[:, 1] << 8) | (values[:, 2] << 16) | (values[:, 3] << 24)

    cases = [(32, 4, 2049), (256, 32, 32769)]
    cases += [(rows, rows // requests, 1025) for rows in (64, 128, 512, 1024, 2048, 4096)]
    for page, rows, group, context in [(p, *case) for p in (64, 128) for case in cases]:
        payload_bytes, scale_bytes = page * 64, page * 4
        page_stride = ((payload_bytes + scale_bytes + 511) // 512) * 512
        pages = (context + page - 1) // page
        q = (torch.randint(-128, 128, (rows, 1, 32, 64), device='cuda', dtype=torch.int8),
             scales(rows * 32).view(rows, 1, 32))
        weights = torch.randn(rows, 32, device='cuda', dtype=torch.bfloat16)
        storage = torch.full((requests * pages, page_stride), 0xAC, device='cuda', dtype=torch.uint8)
        storage[:, :payload_bytes].random_(0, 256)
        storage[:, payload_bytes:payload_bytes + scale_bytes].copy_(
            scales(requests * pages * page).view(torch.uint8).view(-1, scale_bytes))
        cache = storage.as_strided((requests * pages, page, 1, 68), (page_stride, 68, 68, 1))
        backing = torch.zeros((rows, pages + 5), device='cuda', dtype=torch.int32)
        table = backing[:, :pages]
        physical = torch.randperm(requests * pages, device='cuda', dtype=torch.int32).view(requests, pages)
        table.copy_(physical.repeat_interleave(group, dim=0))
        ids = torch.arange(requests, device='cuda', dtype=torch.int32).repeat_interleave(group) + 100003
        pattern = torch.tensor([0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 513, context - 1, context],
                               device='cuda', dtype=torch.int32)
        lengths = pattern.repeat((rows + pattern.numel() - 1) // pattern.numel())[:rows].contiguous()
        indices, counts = make_sparse_kv_block_indices(
            lengths, torch.zeros_like(lengths), block, capacity, seed=20261207,
            request_indices=ids.tolist())

        def run():
            metadata = deep_gemm.get_paged_sparse_mqa_logits_metadata(
                lengths, table, ids, page, indices, torch.int8, block)
            output = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(q, cache, weights, metadata, capacity, block)
            return metadata, output

        # The workspace must be warmed on the same stream used for capture.
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            run()
        stream.synchronize()
        if not check_accuracy:
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            metadata, output = run()

        for state in ('initial', 'changed', 'empty'):
            if state == 'changed':
                q[0].bitwise_xor_(-120)
                q[1].add_(0x01000100)
                weights.mul_(0.75)
                storage[:, :payload_bytes].bitwise_xor_(0x88)
                storage[:, payload_bytes:payload_bytes + scale_bytes].view(torch.int32).add_(0x01000100)
                table.copy_(table.flip(1))
                lengths.copy_(lengths.flip(0))
                new, counts = make_sparse_kv_block_indices(
                    lengths, torch.zeros_like(lengths), block, capacity, seed=20261208,
                    request_indices=ids.tolist())
                indices.copy_(new)
            elif state == 'empty':
                lengths.zero_()
                indices.fill_(2**31 - 1)
                counts = [0] * rows
            output.fill_(float('nan'))
            graph.replay()
            torch.cuda.synchronize()
            expected_meta = ref_paged_sparse_metadata(indices, counts, lengths, table, ids, page, block, capacity)
            verify_paged_sparse_metadata(decode_sparse_metadata(metadata, block), expected_meta, rows, ids)
            written = torch.arange(capacity * block, device='cuda')[None, :] < torch.tensor(counts, device='cuda')[:, None] * block
            assert torch.isnan(output[~written]).all().item()
            if state == 'empty':
                continue
            qr = cast_back_from_fp4(q[0].view(-1, 64), q[1].view(-1, 1), gran_k=32,
                                    use_packed_ue8m0=True).view(rows, 32, 128).float()
            kr = cast_back_from_fp4(storage[:, :payload_bytes].contiguous().view(-1, 64).view(torch.int8),
                                    storage[:, payload_bytes:payload_bytes + scale_bytes].contiguous().view(torch.int32).view(-1, 1),
                                    gran_k=32, use_packed_ue8m0=True).view(-1, page, 128).float()
            # All valid positions fit this width; the full-capacity canary
            # above still checks every unwritten output slot.
            width = min(capacity * block, (context + block - 1) // block * block)
            token = (indices.long()[:, :, None] * block + torch.arange(block, device='cuda')).flatten(1)[:, :width]
            valid = written[:, :width] & (token < lengths[:, None])
            expected = torch.zeros(rows, width, device='cuda')
            for first in range(0, rows, 4):
                last = min(rows, first + 4)
                pos = token[first:last].clamp(0, context - 1)
                p = table[first:last].long().gather(1, pos // page)
                keys = kr[p, pos % page]
                dot = torch.matmul(qr[first:last], keys.transpose(-1, -2))
                expected[first:last] = (dot.relu() * weights[first:last].float()[:, :, None]).sum(1)
            actual = output[:, :width].float().masked_fill(~valid, 0)
            expected.masked_fill_(~valid, 0)
            assert torch.isfinite(actual).all().item()
            error = ((actual.double() - expected.double()).square().sum() /
                     expected.double().square().sum().clamp_min(1e-30)).sqrt().item()
            # P128 and other CU budgets retain the original BF16 head sum.
            limit = 0.004 if page == 64 and deep_gemm.get_num_sms() == 39 else 0.01
            assert error <= limit, (rows, state, error)
            print('SPARSE_FP4_PAGED_CONTRACT_PASS', page, rows, state, error, flush=True)


if __name__ == '__main__':
    test_sparse_fp4_paged()
