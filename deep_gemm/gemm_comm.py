"""BF16 and FP8 AllGather + GEMM and GEMM + ReduceScatter with explicit communication storage and output.

Obtain workspaces collectively after setting the current device. Calls must use
matching shapes, configurations and order on every rank and be serialized across
streams. Warm up before Graph capture and retain workspaces, inputs and outputs
until pending work and captured graphs using them have been released.

BF16 NT and NN resolve lazy negative inputs and reject lazy negative outputs.
Eager writes update the output version. Inference outputs require inference
mode. Graph replay runs only device work, so keep outputs saved for backward
alive and unchanged until backward completes.
"""

import torch
import torch.distributed as dist

from . import _C as cpp

__all__ = [
    'GemmReduceScatterWorkspace',
    'get_workspace_for_gemm_reduce_scatter',
    'fp8_gemm_nt_reduce_scatter',
    'bf16_gemm_nt_reduce_scatter',
    'bf16_gemm_nn_reduce_scatter',
    'GemmAllGatherWorkspace',
    'get_workspace_for_all_gather_gemm',
    'fp8_all_gather_gemm_nt',
    'bf16_all_gather_gemm_nt',
    'bf16_all_gather_gemm_nn',
    'GemmKVWorkspace',
    'get_workspace_for_gemm_all_gather',
    'bf16_gemm_nt_all_gather',
    'get_workspace_for_reduce_scatter_gemm',
    'bf16_reduce_scatter_gemm_nn',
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
        # Finish local writes before any rank can reuse the peer buffers.
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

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
    """Write the BF16 [M/TP,N] row shard of BF16 A[M,K] @ B[N,K].T.

    Each rank rounds its complete GEMM partial to native BF16 before the
    FP32 reduction across sources and final BF16 rounding. Calls and
    workspace lifetime follow ``fp8_gemm_nt_reduce_scatter``.
    """
    if not isinstance(workspace, GemmReduceScatterWorkspace):
        raise ValueError('workspace must be a GemmReduceScatterWorkspace')
    cpp._bf16_gemm_nt_reduce_scatter(lhs, rhs, out, workspace._context)


def bf16_gemm_nn_reduce_scatter(lhs, rhs, out, *, workspace):
    """Write the BF16 [M/TP,N] row shard of A[M,K] @ B[K,N] on M890.

    Both operands are contiguous BF16. The reduction, rounding and workspace
    contract match ``bf16_gemm_nt_reduce_scatter``.
    """
    if not isinstance(workspace, GemmReduceScatterWorkspace):
        raise ValueError('workspace must be a GemmReduceScatterWorkspace')
    cpp._bf16_gemm_nn_reduce_scatter(lhs, rhs, out, workspace._context)


class GemmKVWorkspace(GemmReduceScatterWorkspace):
    """Double-buffered KV rows. Capacity is global rows by KV width."""

    _ranges = ()
    _ce_workspace = None

    # Epochs and flags must remain mutable after an inference-only warm-up.
    @torch.inference_mode(False)
    def _init_communication(self, num_max_rows, num_max_cols):
        # Each source sends whole 16-row MMA packets, even for a one-row shard.
        super()._init_communication(max(num_max_rows, 16 * self.world), num_max_cols)
        self._ranges = tuple(map(_tensor_span, (*self._views, self.peer_ptrs, self._completed,
                                                 self._flag_peers, self._state)))

    @torch.inference_mode(False)
    def _get_ce_context(self):
        if self._ce_workspace is None:
            # The CE transport uses independent reader grants and fixed Graph addresses.
            width = (self.num_max_cols + 63) // 64 * 64
            self._ce_workspace = GemmAllGatherWorkspace(self.group, self.num_max_rows, width)
            self._ce_workspace._storage.ranges.extend(self._ranges)
            self._ranges = self._ce_workspace._storage.ranges
        return self._ce_workspace._context

    def reset_state(self):
        super().reset_state()
        if self._ce_workspace is not None:
            self._ce_workspace.reset_state()


def _shard_context(workspace, lhs, rhs, out):
    if not isinstance(workspace, GemmKVWorkspace):
        raise ValueError('workspace must be a GemmKVWorkspace')
    if any(not isinstance(t, torch.Tensor) or t.ndim != 2 for t in (lhs, rhs, out)):
        raise ValueError('GEMM operands must be matrices')
    _validate_storage((lhs, rhs), out, workspace._ranges)
    return workspace._context


def get_workspace_for_gemm_all_gather(group, num_max_rows, num_max_cols):
    """Allocate storage for the full gathered BF16 projection collectively."""
    return GemmKVWorkspace(group, num_max_rows, num_max_cols)


def bf16_gemm_nt_all_gather(lhs, rhs, out, *, workspace):
    """Write AllGather(lhs[M/TP,K] @ rhs[N,K].T) to BF16 out[M,N] in rank order."""
    cpp._bf16_gemm_nt_all_gather(lhs, rhs, out, _shard_context(workspace, lhs, rhs, out), workspace)


def get_workspace_for_reduce_scatter_gemm(group, num_max_rows, k):
    """Allocate storage for the full BF16 gradient [num_max_rows, k] collectively."""
    return GemmKVWorkspace(group, num_max_rows, k)


def bf16_reduce_scatter_gemm_nn(lhs, rhs, out, *, workspace):
    """Write ReduceScatter(SUM, lhs[M,K]) @ rhs[K,N] to BF16 out[M/TP,N]."""
    cpp._bf16_reduce_scatter_gemm_nn(lhs, rhs, out, _shard_context(workspace, lhs, rhs, out), workspace)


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
    """Own a symmetric allocation and the handles needed by captured Graphs."""

    def __init__(self, storage, size, clear_from):
        import torch.distributed._symmetric_memory as symm

        self.device, self.world = storage.device, storage.world
        self._owned_ranges = storage.ranges
        self.buffer = symm.empty(size, dtype=torch.uint8, device=self.device)
        # Every peer must finish clearing flags before any peer publishes.
        self.buffer[clear_from:].zero_()
        torch.cuda.current_stream(self.device).synchronize()
        self.handle = symm.rendezvous(self.buffer, group=storage.group)
        self._views = [self.handle.get_buffer(r, (size,), torch.uint8) for r in range(self.world)]
        self._peers = torch.tensor([v.data_ptr() for v in self._views], device=self.device, dtype=torch.int64)
        self._dma_prime = None
        storage.handles.append(self.handle)
        storage.retain((self.buffer, *self._views, self._peers))

    def bind(self, rows, k, capacity, epochs, flags):
        self.num_max_rows, self.k = rows, k
        self._capacity, self._epochs, self._flags = capacity, epochs, flags

    def _initialize_transport(self, transfer):
        """Retain the SDK2.2 CE queue Graph before recording user Graphs."""
        rows = min(2, self.num_max_rows // self.world)
        if not rows:
            raise ValueError("workspace has no complete TP row shard")
        chunk = max(1, rows // 2)
        source = torch.zeros(rows, self.k, device=self.device, dtype=torch.bfloat16)
        for _ in range(3):
            transfer(source, chunk)
        torch.cuda.synchronize(self.device)
        self.handle.barrier(channel=0)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            transfer(source, chunk)
        graph.replay()
        torch.cuda.synchronize(self.device)
        self.handle.barrier(channel=0)
        torch.cuda.synchronize(self.device)
        self._dma_prime = source, graph
        self._owned_ranges.append(_tensor_span(source))


class _AGStorage:
    """Keep symmetric handles and local tensors alive independently of plan entries."""

    def __init__(self, group, device):
        self.group, self.world, self.device = group, group.size(), device
        self.carriers, self.handles, self.counters = [], [], []
        self.allocations, self.ranges = [], []

    def check_plan(self, *config):
        # Only construction and plan-cache misses enter this collective. A single
        # peer without the private extension disables CE for the whole group.
        configs = [None] * self.world
        local = (repr(config), cpp._GemmAGContext.has_copy_engine())
        dist.all_gather_object(configs, local, group=self.group)
        if any(plan != local[0] for plan, _ in configs):
            raise ValueError("AllGather workspace configurations must match on all ranks")
        self.ce_available = all(available for _, available in configs)

    def allocate(self, size, clear_from):
        return _AGBuffer(self, size, clear_from)

    def retain(self, tensors, counters=()):
        self.counters.extend(counters)
        for tensor in (*tensors, *counters):
            self.allocations.append(tensor)
            self.ranges.append(_tensor_span(tensor))

    def ready(self):
        for handle in self.handles:
            handle.barrier(channel=0)
        torch.cuda.synchronize(self.device)


class GemmAllGatherWorkspace:
    """Collective workspace for AllGather projections.

    Provide global row capacity and K for BF16 or prequantized FP8.
    For BF16-to-FP8 fusion, provide only fixed_shape=(M, Nlocal, K) and
    the FP8 mode. This preallocates the selected quantization protocol.
    """

    def __init__(self, group, num_max_rows=None, k=None, *, mode="bf16", fixed_shape=None):
        self._initialize(group, num_max_rows, k, mode, fixed_shape)

    def _initialize(self, group, num_max_rows, k, mode, fixed_shape, *, backend="auto",
                    compute_sms=0, tile=None, chunk_rows=0):
        if not isinstance(group, dist.ProcessGroup):
            raise ValueError("group must contain the current rank")
        self.group, self.rank, self.world = group, dist.get_rank(group), group.size()
        if self.world not in (2, 4, 8) or self.rank < 0:
            raise ValueError("AllGather GEMM requires TP2/4/8")
        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("allocate AllGather workspace before capture")
        self.num_sms = cpp.get_num_sms()
        self.quantize = fixed_shape is not None
        # All modes enter this collective before validation, selection or rendezvous.
        self._storage = _AGStorage(group, self.device)
        self._storage.check_plan(mode, backend, self.quantize, num_max_rows, k, fixed_shape,
                                 self.num_sms, compute_sms, tile, chunk_rows)
        if mode not in ("bf16", "channelwise", "blockwise"):
            raise ValueError("expected bf16, channelwise or blockwise")
        n = None
        if self.quantize:
            if (mode == "bf16" or num_max_rows is not None or k is not None
                    or not isinstance(fixed_shape, tuple) or len(fixed_shape) != 3):
                raise ValueError("BF16-input FP8 requires fixed_shape=(M, Nlocal, K) without capacity arguments")
            num_max_rows, n, k = fixed_shape
        if any(type(v) is not int or not 0 < v < 2**31 for v in (num_max_rows, k)):
            raise ValueError("workspace capacities must be positive int32 values")
        if self.num_sms < 2 or type(compute_sms) is not int or not 0 <= compute_sms <= self.num_sms:
            raise ValueError("invalid compute grid budget")
        if self.quantize:
            if type(n) is not int or not 0 < n < 2**31 or n % 2 or num_max_rows % self.world:
                raise ValueError("BF16-input FP8 requires TP-divisible M and even N")
            if k % 512 or k > 8192:
                raise ValueError("BF16-input FP8 requires K512 up to 8192")
        if k % (64 if mode == "bf16" else 128) or (mode != "bf16" and compute_sms):
            raise ValueError("expected BF16 K64 or FP8 K128 with automatic compute budget")
        self.num_max_rows, self.k, self.n, self.mode = num_max_rows, k, n, mode
        precision = mode if mode == "bf16" else "fp8_" + mode
        self._context = cpp._GemmAGContext(self.device.index, self.rank, self.world, num_max_rows, k,
                                           precision, n or 0, compute_sms, backend, self._storage, tile, chunk_rows)
        torch.cuda.current_stream(self.device).synchronize()

    def _retire(self):
        if self._context is None:
            raise RuntimeError("workspace is closed")
        if torch.cuda.current_device() != self.device.index or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("workspace device must be current and outside capture")
        torch.cuda.synchronize(self.device)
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


def get_workspace_for_all_gather_gemm(group, num_max_rows=None, k=None, *, mode="bf16", fixed_shape=None):
    """Create a capacity workspace or a fixed-shape BF16-to-FP8 workspace collectively.

    Set mode to "channelwise" or "blockwise" for FP8. With fixed_shape=(M, Nlocal, K),
    omit num_max_rows and k. Warm each shape before Graph capture.
    """
    return GemmAllGatherWorkspace(group, num_max_rows, k, mode=mode, fixed_shape=fixed_shape)


def bf16_all_gather_gemm_nt(lhs, rhs, out, *, workspace):
    """Write AllGather(lhs[M/TP,K]) @ rhs[Nlocal,K].T into aligned BF16 out."""
    if not isinstance(workspace, GemmAllGatherWorkspace) or workspace.mode != "bf16":
        raise ValueError("workspace must be a BF16 GemmAllGatherWorkspace")
    _check_ag_storage(workspace, (lhs, rhs), out)
    cpp._bf16_all_gather_gemm_nt(lhs, rhs, out, workspace._context)


def bf16_all_gather_gemm_nn(lhs, rhs, out, *, workspace):
    """Write AllGather(lhs[M/TP,K]) @ rhs[K,Nlocal] into BF16 out[M,Nlocal] on M890."""
    if not isinstance(workspace, GemmAllGatherWorkspace) or workspace.mode != "bf16":
        raise ValueError("workspace must be a BF16 GemmAllGatherWorkspace")
    _check_ag_storage(workspace, (lhs, rhs), out)
    cpp._bf16_all_gather_gemm_nn(lhs, rhs, out, workspace._context)


def fp8_all_gather_gemm_nt(lhs, rhs, out, *, workspace):
    """Accept a BF16 shard or (FP8, FP32 scales) and write the projection into aligned BF16 out."""
    if not isinstance(workspace, GemmAllGatherWorkspace) or workspace.mode == "bf16":
        raise ValueError("workspace must be an FP8 GemmAllGatherWorkspace")
    if not isinstance(rhs, (tuple, list)) or len(rhs) != 2:
        raise ValueError("weight must be an FP8 matrix and FP32 scales")
    if isinstance(lhs, torch.Tensor) != workspace.quantize:
        raise ValueError("activation must match the fixed-shape or prequantized workspace")
    inputs = (lhs,) if workspace.quantize else lhs
    if not workspace.quantize and (not isinstance(lhs, (tuple, list)) or len(lhs) != 2):
        raise ValueError("activation must be an FP8 matrix and FP32 scales")
    _check_ag_storage(workspace, (*inputs, *rhs), out)
    cpp._fp8_all_gather_gemm_nt(lhs, rhs, out, workspace._context)
