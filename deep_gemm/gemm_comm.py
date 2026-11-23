"""BF16 and FP8 GEMM + ReduceScatter with explicit communication storage and output.

Obtain workspaces collectively after setting the current device. Calls must use
matching shapes, configurations and order on every rank and be serialized across
streams. Warm up before Graph capture and retain workspaces, inputs and outputs
until pending work and captured graphs using them have been released.
"""

import torch
import torch.distributed as dist

from . import _C as cpp

__all__ = [
    'GemmReduceScatterWorkspace',
    'get_workspace_for_gemm_reduce_scatter',
    'fp8_gemm_nt_reduce_scatter',
    'bf16_gemm_nt_reduce_scatter',
]


class GemmReduceScatterWorkspace:
    """Communication storage returned by ``get_workspace_for_gemm_reduce_scatter``.

    ``num_max_rows`` and ``num_max_cols`` bound the full output dimensions.
    M/N/K and input type are inferred from each call's input tensors. BF16, both
    FP8 quantizations and different shapes can reuse the allocation sequentially.
    The process group, symmetric allocation, handle, peer tables and epochs
    belong to this workspace; outputs always belong to the caller.

    Tiles adapt automatically to fusion resource requirements. TP1 uses the
    native dense GEMM without allocating communication buffers.
    """

    def __init__(self, group, num_max_rows, num_max_cols):
        if not isinstance(group, dist.ProcessGroup):
            raise ValueError('group must be a process group containing the current rank')
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        if self.world not in (1, 2, 4, 8) or self.rank < 0:
            raise ValueError('GEMM + RS supports TP1, TP2, TP4 and TP8')
        self.device = torch.device('cuda', torch.cuda.current_device())
        capacities = [(num_max_rows, num_max_cols)]
        if self.world > 1:
            capacities = [None] * self.world
            dist.all_gather_object(capacities, (num_max_rows, num_max_cols), group=group)
        if any(
            type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0 or cols % 16
            for rows, cols in capacities
        ):
            raise ValueError('workspace capacities must be positive integers, with columns divisible by 16')
        if any(capacity != capacities[0] for capacity in capacities):
            raise ValueError('GEMM + RS requires the same workspace capacities on all ranks')
        self.num_max_rows, self.num_max_cols = num_max_rows, num_max_cols
        self.group = group
        self.buffer = self.handle = self._state = None
        if self.world > 1:
            self._init_communication(num_max_rows, num_max_cols)
        self._context = cpp._GemmRSContext(
            self.device.index, self.rank, self.world, num_max_rows, num_max_cols, self.buffer, self._state
        )

    def _init_communication(self, num_max_rows, num_max_cols):
        local_capacity = (num_max_rows + self.world - 1) // self.world
        packet = 4 if local_capacity < 8 else (8 if local_capacity < 16 else 16)
        packet_rows = (local_capacity + 2 * packet - 2) // packet * packet
        self._phase_elements = (self.world * packet_rows * num_max_cols + 127) // 128 * 128
        if self._phase_elements > 2**31 - 1:
            raise ValueError('GEMM + RS workspace packet indices must fit in int32')
        self._phase_bytes = self._phase_elements * 2
        # BN is at least 16, so columns bound every per-tile notification.
        self._chunk_capacity = num_max_cols // 16
        self._allocate(2 * self._phase_bytes, self.world * (1 + self._chunk_capacity) * 128)
        self._slots = self.buffer[: 2 * self._phase_bytes].view(torch.bfloat16).view(2, self._phase_elements)
        self._completed = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._reset_tensors = [self._flags, self._completed]
        # Immutable capacity/layout metadata; no per-call shapes or outputs.
        words = [
            self.peer_ptrs.data_ptr(),
            self._flag_peers.data_ptr(),
            self._completed.data_ptr(),
            self._phase_elements,
            self.rank,
            self._chunk_capacity,
        ]
        self._state = torch.tensor(words, dtype=torch.int64, device=self.device)
        self._ready()

    def _allocate(self, payload_bytes, flag_bytes):
        self._flag_offset = (payload_bytes + 255) // 256 * 256
        total = self._flag_offset + flag_bytes
        try:
            import torch.distributed._symmetric_memory as symm
        except ImportError as error:
            raise RuntimeError(
                'multi-rank GEMM + RS requires a PPU-enabled PyTorch build with '
                'torch.distributed._symmetric_memory support'
            ) from error

        self.buffer = symm.empty(total, dtype=torch.uint8, device=self.device)
        self.handle = symm.rendezvous(self.buffer, group=self.group)
        self._views = [self.handle.get_buffer(r, (total,), torch.uint8) for r in range(self.world)]
        self.peer_ptrs = torch.tensor([v.data_ptr() for v in self._views], dtype=torch.int64, device=self.device)
        self._flag_peers = self.peer_ptrs + self._flag_offset
        self._flags = self.buffer[self._flag_offset :].view(torch.int32)
        self._flags.zero_()

    def _ready(self):
        if self.handle is not None:
            self.handle.barrier(channel=0)
        torch.cuda.synchronize(self.device)

    def reset_state(self):
        """Collectively reset epochs before 2**31 calls, outside Graph capture.

        Retire pending calls first. Buffer addresses remain stable, allowing
        existing captured graphs to be replayed after the reset.
        """
        if self.world == 1:
            return
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError('reset_state requires the workspace device to be current')
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('reset_state cannot run during Graph capture')
        torch.cuda.synchronize(self.device)
        self._ready()
        for tensor in self._reset_tensors:
            tensor.zero_()
        self._ready()


def get_workspace_for_gemm_reduce_scatter(group, num_max_rows, num_max_cols):
    """Allocate reusable single-host PPU0015 TP1/2/4/8 communication storage.

    Call collectively with the selected process group after setting the current
    device, outside Graph capture. Capacities bound the full GEMM output M/N;
    K and quantization are determined by each call. Column capacity is divisible by
    16. All ranks use identical capacities. No output tensor is allocated.
    """
    return GemmReduceScatterWorkspace(group, num_max_rows, num_max_cols)


def fp8_gemm_nt_reduce_scatter(lhs, rhs, out, *, workspace):
    """Write the BF16 row shard of an NT FP8 GEMM into ``out``.

    Infer M/N/K from ``lhs[0]: [M,K]`` and ``rhs[0]: [N,K]``. FP32 scales
    select blockwise (A[M,K/128], W[ceil(N/128),K/128]) or channelwise
    (A[M,1], W[N,1]) quantization. Blockwise requires K>512 and K%128=0;
    channelwise supports K%32=0. M must be divisible by TP; local M can be
    any positive integer. ``out`` must be contiguous BF16 [M/TP,N] and
    16-byte aligned for TP>1. It must not overlap the inputs or workspace buffer.
    ``workspace`` owns capacity and communication state, independently of K and
    actual M/N. All ranks use matching shapes and SM budgets.
    TP1 uses the native GEMM.
    The operation returns None, like the existing GEMM interfaces.
    """
    if not isinstance(workspace, GemmReduceScatterWorkspace):
        raise ValueError('workspace must be a GemmReduceScatterWorkspace')
    cpp._fp8_gemm_nt_reduce_scatter(lhs, rhs, out, workspace._context)


def bf16_gemm_nt_reduce_scatter(lhs, rhs, out, *, workspace):
    """Write the BF16 [M/TP,N] row shard of BF16 A[M,K] @ B[N,K].

    Each rank rounds its complete GEMM partial to native BF16 before the
    FP32 reduction across sources and final BF16 rounding. Calls and
    workspace lifetime follow ``fp8_gemm_nt_reduce_scatter``.
    """
    if not isinstance(workspace, GemmReduceScatterWorkspace):
        raise ValueError('workspace must be a GemmReduceScatterWorkspace')
    cpp._bf16_gemm_nt_reduce_scatter(lhs, rhs, out, workspace._context)
