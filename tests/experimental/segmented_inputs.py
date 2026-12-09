import torch
from deep_gemm.utils.math import per_token_cast_to_fp8, per_block_cast_to_fp8


def pack(exponents):
    words = exponents.contiguous().view(torch.int32)
    result = torch.empty_strided(
        words.shape, (1, (words.size(0) + 3) // 4 * 4),
        dtype=torch.int32, device='cuda')
    return result.copy_(words)


def inputs(m, n, k):
    x = torch.randn(m, k, dtype=torch.bfloat16,
                    generator=torch.Generator().manual_seed(677))
    w = torch.randn(n, k, dtype=torch.bfloat16,
                    generator=torch.Generator().manual_seed(173))
    aq, sa = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32)
    bq, sb = per_block_cast_to_fp8(w, use_ue8m0=True, gran_k=32)
    sb = sb.repeat_interleave(32, dim=0)[:n].contiguous()
    sa = pack((sa.float().view(torch.int32) >> 23).to(torch.uint8))
    sb = pack((sb.float().view(torch.int32) >> 23).to(torch.uint8))
    storage = torch.full((m, k // 256, 384), float('nan'),
                         dtype=aq.dtype, device='cuda')
    a = storage[:, :, :256].copy_(aq.cuda().reshape(m, -1, 256))
    return (a, sa), (bq.cuda(), sb), x.cuda() @ w.cuda().T
