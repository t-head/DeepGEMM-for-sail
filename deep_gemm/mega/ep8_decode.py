"""Experimental EP8 decode for MXFP4 SwiGLU experts on PPU0015."""

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from .. import _C


class EP8Decode:
    """Create once per EP group and capacity, outside graph capture.

    Each rank owns a contiguous expert bank. Choose the current device before
    construction. All ranks must use the same capacity and call forwards
    serially in lockstep. Retain this object until the last replay completes.
    """

    fused_routing_topk = (6, 10)

    # Top-k selects a complete layout, not an independent tuning parameter.
    # (hidden, intermediate, experts per rank, packet bytes, staging bytes)
    _layouts = {8: (6144, 2048, 32, 3328, 3584),
                6: (4096, 2048, 32, 2304, 2560),
                10: (2560, 640, 64, 1408, 1536)}

    @classmethod
    def supports_layout(cls, topk: int) -> bool:
        return topk in cls._layouts and cls.supports_device()

    @staticmethod
    def supports_device() -> bool:
        """Check the host extension and current architecture without allocating."""
        return (getattr(getattr(_C, "_EP8DecodePlan", None), "version", 0) >= 4 and torch.cuda.is_available()
                and torch.cuda.get_device_capability() == (8, 9))

    @staticmethod
    def select_graph(group, x, ids, *, standard, replicated):
        """Collective admission for unknown layouts, once outside capture.

        Compare raw BF16 and slot IDs, conservatively rejecting even differences
        that quantization would erase. Weights are applied by each source.
        Return the same graph choice on all ranks, defaulting to standard.
        """
        if group.size() != 8:
            return standard
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("sample EP8 inputs before graph capture")
        topk = ids.size(1) if ids.ndim == 2 else 0
        if topk in EP8Decode.fused_routing_topk and ids.dtype == torch.int32:
            # Normalize the optional sample across peers before byte comparison.
            ids = ids.long()
        valid = (topk in EP8Decode._layouts and x.ndim == 2
                 and x.size(1) == EP8Decode._layouts[topk][0] and 1 <= x.size(0) <= 128
                 and x.dtype == torch.bfloat16 and ids.dtype == torch.int64
                 and ids.shape == (x.size(0), topk) and x.is_cuda and ids.device == x.device
                 and x.device.index == torch.cuda.current_device())
        device = torch.device("cuda", torch.cuda.current_device())
        rows = torch.tensor([topk * 256 + x.size(0) if valid else 0], device=device, dtype=torch.int32)
        counts = [torch.empty_like(rows) for _ in range(8)]
        dist.all_gather(counts, rows, group=group)
        sizes = torch.cat(counts).tolist()
        if not sizes[0] or len(set(sizes)) != 1:
            return standard
        # Exact comparison, no hash collisions or floating point reduction.
        packet = torch.cat((x.contiguous().view(torch.uint8), ids.contiguous().view(torch.uint8)), 1)
        reference = packet.clone()
        dist.broadcast(reference, src=dist.get_global_rank(group, 0), group=group)
        mismatch = torch.any(packet != reference).to(torch.int32)
        dist.all_reduce(mismatch, op=dist.ReduceOp.MAX, group=group)
        return standard if mismatch.item() else replicated

    def __init__(self, group: dist.ProcessGroup, max_tokens: int, *, topk: int = 8):
        if group.size() != 8:
            raise ValueError("expected EP8 and 1..128 tokens per rank")
        self.group, self.rank, self.max_tokens = group, group.rank(), max_tokens
        rows = (max_tokens + 31) // 32 * 32
        device = torch.device("cuda", torch.cuda.current_device())
        valid = topk in self._layouts and 1 <= max_tokens <= 128
        capacity = torch.tensor([topk * 256 + max_tokens if valid else 0],
                                dtype=torch.int32, device=device)
        capacities = [torch.empty_like(capacity) for _ in range(8)]
        dist.all_gather(capacities, capacity, group=group)
        sizes = torch.cat(capacities).tolist()
        if not sizes[0] or len(set(sizes)) != 1:
            raise ValueError("EP8 capacities (1..128) and supported layouts must match across ranks")
        h, i, local, packet, stage = self._layouts[topk]
        self._plan = _C._EP8DecodePlan(rows, topk)

        # Eight epochs of dispatch counters. Return data alternates between
        # two banks, followed by one cache line of completion flags per peer.
        message_bytes = 8 * rows * packet
        bank_bytes = topk * 128 * h * 2
        inbox = symm.empty(message_bytes + 8 * 8 * local * 4, dtype=torch.uint8, device=device)
        replies = symm.empty(2 * bank_bytes + 8 * 128, dtype=torch.uint8, device=device)
        self._inbox = symm.rendezvous(inbox, group=group)
        self._replies = symm.rendezvous(replies, group=group)
        flags = inbox[message_bytes:].view(torch.int32).zero_()
        replies.zero_()
        offsets = [int(p) - inbox.data_ptr() for p in self._inbox.buffer_ptrs]
        sources = torch.empty((local, 1024), dtype=torch.int32, device=device)
        epoch = torch.zeros(1, dtype=torch.int32, device=device)
        descriptor = [*self._replies.buffer_ptrs, sources.data_ptr(), epoch.data_ptr(),
                      1024, 128, self.rank, bank_bytes]
        self._buffers = [
            torch.empty((local, 1024, h // 2), dtype=torch.uint8, device=device),
            torch.empty((local, h // 64, 1024), dtype=torch.uint16, device=device),
            sources, torch.empty(local, dtype=torch.int32, device=device),
            inbox[:message_bytes], flags,
            torch.empty((rows, stage), dtype=torch.uint8, device=device),
            torch.zeros(32, dtype=torch.int32, device=device), epoch,
            torch.tensor(offsets, dtype=torch.int64, device=device),
            torch.empty((local, 1024, i // 2), dtype=torch.uint8, device=device),
            torch.empty((local, i // 64, 1024), dtype=torch.uint16, device=device),
            replies, torch.tensor(descriptor, dtype=torch.int64, device=device),
            torch.empty((rows, topk), dtype=torch.int64, device=device),
            torch.empty((rows, topk), dtype=torch.float32, device=device),
        ]
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def __call__(self, x, ids, weights, w1, w2, out, *, routing_scale=1.0):
        """Run one decode step on the current stream and return out.

        x/out are contiguous BF16 [T,H]. ids and weights are contiguous
        int64 and FP32 [T,K]. Top-6 and Top-10 also accept int32 IDs
        and apply routing_scale in dispatch. Use distinct
        valid expert IDs per row or -1 to mask
        a slot. Pass the two pairs from transform_weights_for_mega_moe.
        """
        if not 1 <= x.size(0) <= self.max_tokens:
            raise ValueError("token count outside EP8 workspace capacity")
        self._plan.run(self._buffers, x, ids, weights, w1, w2, out, self.rank, routing_scale)
        return out
