"""BF16 and FP8 AllGather + GEMM and GEMM + ReduceScatter with explicit communication storage and output.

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
    'GemmAllGatherWorkspace',
    'get_workspace_for_all_gather_gemm',
    'fp8_all_gather_gemm_nt',
    'bf16_all_gather_gemm_nt',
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
        total = cpp._get_gemm_rs_workspace_size(num_max_rows, num_max_cols, self.world)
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
        self._completed = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._slots, self._flags, self._flag_peers, self._state = cpp._init_gemm_rs_workspace(
            self.buffer, self.peer_ptrs, self._completed, self.rank, num_max_rows, num_max_cols
        )
        self._flags.zero_()
        self._reset_tensors = [self._flags, self._completed]
        self._ready()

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


def _normalize_gemm_comm_configs(configs):
    if configs is None:
        return None
    if not isinstance(configs, (tuple, list)) or len(configs) != 8:
        raise ValueError('configs must contain num_sms, BM, BN, BK, WM, WN, stages and SMEM')
    if not isinstance(configs[7], (tuple, list)) or len(configs[7]) != 3:
        raise ValueError('configs SMEM must contain three integers')
    configs = (*configs[:7], tuple(configs[7]))
    if any(type(value) is not int for value in (*configs[:7], *configs[7])):
        raise ValueError('configs entries must be integers')
    return configs


def _tensor_span(tensor):
    elements = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return tensor.data_ptr(), tensor.data_ptr() + elements * tensor.element_size()


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _validate_storage(inputs, output, owned):
    sources, destination = tuple(map(_tensor_span, inputs)), _tensor_span(output)
    if any(_overlaps(destination, source) for source in sources):
        raise ValueError("output must not alias operands")
    if any(_overlaps(operand, allocation) for operand in (*sources, destination) for allocation in owned):
        raise ValueError("operands must not alias workspace")


class _AGBuffer:
    """A symmetric payload, readiness flags and epochs shared by native consumers."""

    def __init__(self, storage, num_max_rows, k):
        self.device, self.world = storage.device, storage.world
        self.num_max_rows, self.k, self.num_sms = num_max_rows, k, storage.num_sms
        self._owned_ranges = storage.ranges
        self._phase_elements = (num_max_rows * k + 127) // 128 * 128
        self._capacity = (num_max_rows + self.world - 1) // self.world
        self._flag_offset = self._phase_elements * 2
        flag_lines = self.world * self._capacity + 1 + self.world * self.num_sms
        if flag_lines > (2**31 - 1) // 32:
            raise ValueError("readiness offsets exceed int32 indexing")
        total = self._flag_offset + flag_lines * 128
        import torch.distributed._symmetric_memory as symm

        self.buffer = symm.empty(total, dtype=torch.uint8, device=self.device)
        self._flags = self.buffer[self._flag_offset :].view(torch.int32)
        # Peers can use the readiness flags as soon as rendezvous returns.
        self._flags.zero_()
        stream = torch.hggc.current_stream(self.device)
        stream.synchronize()
        self.handle = symm.rendezvous(self.buffer, group=storage.group)
        self._views = [self.handle.get_buffer(r, (total,), torch.uint8) for r in range(self.world)]
        self._peers = torch.tensor([v.data_ptr() for v in self._views], device=self.device, dtype=torch.int64)
        self._flag_peers = self._peers + self._flag_offset
        # CE uses slot zero. Resident kernels use one slot per launched CTA.
        self._epochs = torch.zeros(self.num_sms, device=self.device, dtype=torch.int64)
        self._epoch32 = self._epochs.view(torch.int32)[:1]
        self._state = torch.tensor(
            [
                self._peers.data_ptr(),
                self._flag_peers.data_ptr(),
                self._epochs.data_ptr(),
                self._phase_elements,
                self._capacity,
            ],
            device=self.device,
            dtype=torch.int64,
        )
        self._payloads = [v[: self._phase_elements * 2].view(torch.bfloat16) for v in self._views]
        self._peer_flags = [v[self._flag_offset :].view(torch.int32) for v in self._views]

        self._dma_prime = None
        storage.carriers.append(self)
        storage.handles.append(self.handle)
        storage.retain(self.buffer, *self._views, self._epochs, self._peers, self._flag_peers, self._state)
        storage.counters.extend((self._epochs, self._flags))
        stream.synchronize()

    def _initialize_transport(self, transfer):
        """Retain the SDK2.2 CE queue Graph before recording user Graphs."""
        rows = min(2, self.num_max_rows // self.world)
        if not rows:
            raise ValueError("workspace has no complete TP row shard")
        chunk = max(1, rows // 2)
        source = torch.zeros(rows, self.k, device=self.device, dtype=torch.bfloat16)
        for _ in range(3):
            transfer(source, chunk)
        torch.hggc.synchronize(self.device)
        self.handle.barrier(channel=0)
        torch.hggc.synchronize(self.device)
        graph = torch.hggc.CUDAGraph()
        with torch.hggc.graph(graph):
            transfer(source, chunk)
        graph.replay()
        torch.hggc.synchronize(self.device)
        self.handle.barrier(channel=0)
        torch.hggc.synchronize(self.device)
        self._dma_prime = source, graph
        self._owned_ranges.append(_tensor_span(source))


class _AGStorage:
    """Own allocations for the context. Only cache misses call the allocation methods."""

    def __init__(self, workspace):
        self.group, self.rank, self.world = workspace.group, workspace.rank, workspace.world
        self.device, self.num_sms = workspace.device, workspace.num_sms
        self.max_rows, self.k = workspace.num_max_rows, workspace.k
        self.quantize = workspace.quantize
        self.carriers, self.handles, self.counters = [], [], []
        self.allocations, self.ranges = [], []
        if workspace.mode == "bf16":
            self.base = _AGBuffer(self, self.max_rows, self.k)

    def retain(self, *tensors):
        self.allocations.extend(tensors)
        self.ranges.extend(map(_tensor_span, tensors))

    def ready(self):
        for handle in self.handles:
            handle.barrier(channel=0)
        torch.hggc.synchronize(self.device)

    def resident(self, m, n, split):
        carrier = _AGBuffer(self, 2 * m, self.k)
        partials = None
        if split:
            partials = torch.empty((2, m, n), device=self.device, dtype=torch.float32)
            self.retain(partials)
        return carrier._state, partials

    def exchange(self, n):
        weights = _AGBuffer(self, n * self.world, self.k)
        outputs = _AGBuffer(self, self.max_rows, n)
        gathered = weights._payloads[self.rank][:n * self.world * self.k].view(-1, self.k)
        matrix = torch.empty(self.max_rows * n, device=self.device, dtype=torch.bfloat16)
        send = torch.empty_like(matrix)
        self.retain(matrix, send)
        return weights, outputs, gathered, matrix, send

    def peer(self, m, n, groups, chunk_rows, parts, tiles, per_peer, stride_m, stride_k):
        import torch.distributed._symmetric_memory as symm

        rows = m // self.world
        scale = torch.empty((rows, groups), dtype=torch.float32, device=self.device)
        if self.quantize:
            stride_m, stride_k = scale.stride()
        offset = (m * self.k + 511) // 512 * 512
        # Native Blockwise MMA uses a 32-row scale pitch; other layouts fit in this capacity.
        scale_rows = (m + 31) // 32 * 32
        phase = (offset + scale_rows * groups * 4 + 511) // 512 * 512
        chunks = (m // self.world + chunk_rows - 1) // chunk_rows if chunk_rows else 1
        flagoff = phase * 2
        total = flagoff + self.world * (chunks + 1) * 128
        buffer = symm.empty(total, dtype=torch.uint8, device=self.device)
        # Complete local flag initialization before advertising the buffer.
        # Rendezvous returns after every rank has initialized its own flags.
        buffer[flagoff:].zero_()
        for plane in range(2):
            buffer[plane * phase + offset:(plane + 1) * phase].zero_()
        stream = torch.hggc.current_stream(self.device)
        stream.synchronize()
        handle = symm.rendezvous(buffer, group=self.group)
        views = [handle.get_buffer(r, (total,), torch.uint8) for r in range(self.world)]
        peers = torch.tensor([v.data_ptr() for v in views], device=self.device, dtype=torch.int64)
        flags = peers + flagoff
        tickets = torch.zeros(self.num_sms * 8, device=self.device, dtype=torch.int64)
        counts = torch.zeros(self.world * chunks + (2 if self.quantize else 1),
                             device=self.device, dtype=torch.int64)
        words = [peers.data_ptr(), flags.data_ptr(), tickets.data_ptr(), counts.data_ptr(),
                 phase, offset, stride_m, self.rank if per_peer else stride_k]
        if parts > 1:
            partials = torch.empty((parts, m, n), device=self.device, dtype=torch.float32)
            arrivals = torch.zeros(tiles, device=self.device, dtype=torch.int64)
            words.extend((partials.data_ptr(), arrivals.data_ptr()))
            self.retain(partials, arrivals)
            self.counters.append(arrivals)
        state = torch.tensor(words, device=self.device, dtype=torch.int64)
        self.retain(buffer, *views, peers, flags, tickets, counts, state, scale)
        self.handles.append(handle)
        self.peer_counters = (buffer[flagoff:], tickets, counts)
        self.counters.extend(self.peer_counters)
        stream.synchronize()
        return state, scale

    def native(self, m, groups, bm):
        import torch.distributed._symmetric_memory as symm

        carrier = _AGBuffer(self, m, self.k // 2)
        scale_rows = (m + 31) // 32 * 32
        buffer = symm.empty(scale_rows * groups, dtype=torch.float32, device=self.device)
        buffer.zero_()
        torch.hggc.current_stream(self.device).synchronize()
        handle = symm.rendezvous(buffer, group=self.group)
        views = [handle.get_buffer(r, (scale_rows * groups,), torch.float32) for r in range(self.world)]
        scale_peers = torch.tensor([v.data_ptr() for v in views], device=self.device, dtype=torch.int64)
        stage_tickets = torch.zeros(self.num_sms * (8 if self.quantize else 1) + 1,
                                    device=self.device, dtype=torch.int64)
        state = torch.tensor([carrier._peers.data_ptr(), carrier._flag_peers.data_ptr(),
                              carrier._epoch32.data_ptr(), scale_peers.data_ptr(), carrier._capacity,
                              bm, stage_tickets.data_ptr(), self.num_sms],
                             device=self.device, dtype=torch.int64)

        torch.hggc.current_stream(self.device).synchronize()
        self.handles.append(handle)
        carrier.stage_tickets = stage_tickets
        self.counters.append(stage_tickets)
        self.retain(buffer, *views, scale_peers, stage_tickets, state)
        rows = m // self.world
        local = slice(self.rank * rows, (self.rank + 1) * rows)
        codes = carrier.buffer[:m * self.k].view(torch.float8_e4m3fn).view(m, self.k)
        scales = buffer.view(groups, -1).T[:m]
        return carrier, state, codes[local], scales[local]

    def packet(self, m, groups, padding, tile):
        unit = 32 if tile else 1
        width, rows = self.k + padding, m // self.world
        carrier = _AGBuffer(self, m // unit, width // 2 * unit)
        packet = carrier.buffer[:m * width].view(m, width).narrow(0, self.rank * rows, rows)
        packet.zero_()
        if tile:
            data = packet[:tile].view(-1)
            codes = data[:tile * self.k].view(torch.float8_e4m3fn).view(tile, self.k)
            scales = data[tile * self.k:].view(torch.float32).view(groups, tile).T
        else:
            codes = packet.view(torch.float8_e4m3fn)[:, :self.k]
            scales = packet.view(torch.float32)[:, self.k // 4:self.k // 4 + groups]
        scale_peers = carrier._peers + (tile or 1) * self.k
        state = torch.tensor([carrier._peers.data_ptr(), carrier._flag_peers.data_ptr(),
                              carrier._epoch32.data_ptr(), scale_peers.data_ptr(), carrier._capacity,
                              0, 0, self.num_sms], dtype=torch.int64, device=self.device)
        self.retain(scale_peers, state)
        send = packet.view(torch.bfloat16).view(-1, carrier.k)
        return carrier, state, codes, scales, packet, send


class GemmAllGatherWorkspace:
    """Workspace for BF16 or quantized FP8 AllGather projections.

    BF16 uses global row capacity and a fixed K; N is inferred per call.
    FP8 ``mode`` is channelwise or blockwise. With quantize=True, M/N/K
    are fixed and activation input is BF16; with quantize=False, num_max_rows
    is capacity and N is inferred per call from FP8 operands. Internal layouts
    and transport objects are private to this module.
    """

    def __init__(self, group, num_max_rows, k, backend="auto", *, mode="bf16", n=None, compute_sms=0,
                 quantize=True):
        if not isinstance(group, dist.ProcessGroup):
            raise ValueError("group must contain the current rank")
        if type(quantize) is not bool:
            raise ValueError("quantize must be a bool")

        self.group, self.rank, self.world = group, dist.get_rank(group), group.size()
        self.device = torch.device("hggc", torch.hggc.current_device())
        self.num_sms = cpp.get_num_sms()
        if mode not in ("bf16", "channelwise", "blockwise") or backend not in ("auto", "ce"):
            raise ValueError("expected bf16, channelwise or blockwise with backend auto or ce")
        if self.world not in (2, 4, 8) or self.rank < 0:
            raise ValueError("AllGather GEMM requires TP2/4/8")
        if mode == "bf16" and backend == "auto":
            capacities = [None] * self.world
            dist.all_gather_object(capacities, (num_max_rows, k, self.num_sms, backend, compute_sms), group=group)
            if any(c != capacities[0] for c in capacities):
                raise ValueError("workspace capacities/configurations must match on all ranks")
        if any(type(v) is not int or not 0 < v < 2**31 for v in (num_max_rows, k)):
            raise ValueError("workspace capacities must be positive int32 values")
        if self.num_sms < 2 or type(compute_sms) is not int or not 0 <= compute_sms <= self.num_sms:
            raise ValueError("invalid compute grid budget")
        self.quantize = mode != "bf16" and quantize
        if self.quantize:
            if backend != "auto" or type(n) is not int or not 0 < n < 2**31 or n % 2 or num_max_rows % self.world:
                raise ValueError("BF16-input FP8 requires automatic dispatch, TP-divisible M and even N")
            groups = 1 if mode == "channelwise" else k // 128
            if k % 512 or k > 8192 or num_max_rows // self.world * (k + 4 * groups) >= 2**31:
                raise ValueError("BF16-input FP8 requires K512 up to 8192 and int32 payload offsets")
        elif n is not None:
            raise ValueError("BF16 and prequantized FP8 infer N from the weight; omit n")
        if k % (64 if mode == "bf16" else 128) or (mode != "bf16" and compute_sms):
            raise ValueError("expected BF16 K64 or FP8 K128 with automatic compute budget")
        if torch.hggc.is_current_stream_capturing():
            raise RuntimeError("allocate AllGather workspace before capture")
        self.num_max_rows, self.k, self.n, self.mode = num_max_rows, k, n, mode
        self._storage = _AGStorage(self)
        precision = mode if mode == "bf16" else "fp8_" + mode
        self._context = cpp._GemmAGContext(self.device.index, self.rank, self.world, num_max_rows,
                                           k, precision, n or 0, compute_sms, backend, self._storage)

    def _retire(self):
        if self._context is None:
            raise RuntimeError("workspace is closed")
        if torch.hggc.current_device() != self.device.index or torch.hggc.is_current_stream_capturing():
            raise RuntimeError("workspace device must be current and outside capture")
        torch.hggc.synchronize(self.device)
        self._storage.ready()

    def close(self):
        """Collectively release retained graphs, streams and buffers after the last replay."""
        if self._context is not None:
            self._retire()
            for carrier in self._storage.carriers:
                carrier._dma_prime = None
            self._context = self._storage = None

    def reset_state(self):
        """Collectively reset producer epochs while preserving captured addresses."""
        self._retire()
        for counter in self._storage.counters:
            counter.zero_()
        self._storage.ready()


def _check_ag_storage(workspace, inputs, out):
    if workspace._context is None:
        raise RuntimeError("workspace is closed")
    if any(not isinstance(t, torch.Tensor) or t.ndim != 2 for t in (*inputs, out)):
        raise ValueError("AllGather operands must be matrices")
    _validate_storage(inputs, out, workspace._storage.ranges)


def get_workspace_for_all_gather_gemm(group, num_max_rows, k, backend="auto", *,
                                     mode="bf16", n=None, compute_sms=0, quantize=True):
    """Collectively create BF16/FP8 storage before warm-up and Graph capture.

    BF16 treats num_max_rows as global capacity. FP8 requires n, treats it as
    the fixed global M, and fuses BF16 activation quantization with transport
    and GEMM. Set quantize=False and omit n for already-quantized FP8
    input and capacity-based M/N reuse. Both FP8 quantizations use this same
    factory and execution API. BF16-input FP8 selects tiles automatically;
    explicit configs are supported by BF16 and already-quantized FP8 only.
    """
    return GemmAllGatherWorkspace(group, num_max_rows, k, backend, mode=mode, n=n,
                                  compute_sms=compute_sms, quantize=quantize)


def bf16_all_gather_gemm_nt(lhs, rhs, out, *, workspace, configs=None, chunk_rows=None):
    """Write AllGather(lhs[M/TP,K]) @ rhs[Nlocal,K].T into out[M,Nlocal].

    Returns None. All transfers and math finish on the caller stream. Inputs
    must be ready on that stream. No N padding is needed for even local N.
    Auto selects resident peer producers, readiness-aware CE transfers, or
    weight/output exchange for narrow projections.
    Omit chunk_rows to derive publication granularity from shard bytes and CU coverage.
    Warm every selected shape and output layout before Graph capture.
    """
    if not isinstance(workspace, GemmAllGatherWorkspace) or workspace.mode != "bf16":
        raise ValueError("workspace must be a BF16 GemmAllGatherWorkspace")
    if chunk_rows is not None and (type(chunk_rows) is not int or not 0 < chunk_rows < 2**31):
        raise ValueError("chunk_rows must be a positive integer")
    _check_ag_storage(workspace, (lhs, rhs), out)
    cpp._bf16_all_gather_gemm_nt(lhs, rhs, out, workspace._context,
                                 _normalize_gemm_comm_configs(configs), chunk_rows or 0)


def fp8_all_gather_gemm_nt(lhs, rhs, out, *, workspace, configs=None):
    """Write an AllGather FP8 projection into BF16 ``out[M,Nlocal]``.

    A BF16 activation shard uses the common workspace factory with an FP8
    mode; that workspace owns quantization, communication and GEMM. An
    already-quantized (FP8, FP32 scales) pair uses quantize=False in the
    same factory. Explicit configs apply only to already-quantized activations;
    BF16-input FP8 uses the automatic configuration fixed by its workspace.
    Both input representations return None after enqueueing one
    complete operation on the caller stream.
    """
    if not isinstance(workspace, GemmAllGatherWorkspace) or workspace.mode == "bf16":
        raise ValueError("workspace must be an FP8 GemmAllGatherWorkspace")
    if not isinstance(rhs, (tuple, list)) or len(rhs) != 2:
        raise ValueError("weight must be an FP8 matrix and FP32 scales")
    if workspace.quantize:
        if configs is not None:
            raise ValueError("BF16-input FP8 requires automatic configs; omit configs")
        _check_ag_storage(workspace, (lhs, *rhs), out)
    else:
        if not isinstance(lhs, (tuple, list)) or len(lhs) != 2:
            raise ValueError("activation must be an FP8 matrix and FP32 scales")
        _check_ag_storage(workspace, (*lhs, *rhs), out)
    cpp._fp8_all_gather_gemm_nt(lhs, rhs, out, workspace._context, _normalize_gemm_comm_configs(configs))
