"""BF16 and FP8 GEMM fused with ReduceScatter or AllGather.

Obtain workspaces collectively after setting the current device. Calls must use
matching shapes, configurations and order on every rank and be serialized across
streams. Warm up before Graph capture and retain workspaces, inputs and outputs
until pending work and captured graphs using them have been released.
"""

import math
import weakref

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

    ``tile_policy='rs_aware'`` adapts native tiles to fusion resource requirements;
    ``tile_policy='native'`` uses native tile selection. Per-call ``configs`` override
    either policy. Owner alignment and available work select the backend automatically.
    TP1 uses the native dense GEMM without communication.
    """

    def __init__(self, group, num_max_rows, num_max_cols, *, tile_policy='rs_aware'):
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
        local_capacity = (num_max_rows + self.world - 1) // self.world
        packet = 4 if local_capacity < 8 else (8 if local_capacity < 16 else 16)
        packet_rows = (local_capacity + 2 * packet - 2) // packet * packet
        self._phase_elements = (self.world * packet_rows * num_max_cols + 127) // 128 * 128
        if self._phase_elements > 2**31 - 1:
            raise ValueError('GEMM + RS workspace packet indices must fit in int32')
        if tile_policy not in ('rs_aware', 'native'):
            raise ValueError('tile_policy must be rs_aware or native')
        self.group, self.tile_policy = group, tile_policy
        self._configs = {}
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
        if self.world == 1:
            self.buffer = torch.empty(total, dtype=torch.uint8, device=self.device)
            self.handle = None
            self._views = [self.buffer]
        else:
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

    @staticmethod
    def _normalize_configs(configs):
        if configs is not None:
            if not isinstance(configs, (tuple, list)) or len(configs) != 8:
                raise ValueError('configs must contain num_sms, BM, BN, BK, WM, WN, stages and SMEM')
            if not isinstance(configs[7], (tuple, list)) or len(configs[7]) != 3:
                raise ValueError('configs SMEM must contain three integers')
            configs = (*configs[:7], tuple(configs[7]))
            if any(type(value) is not int for value in (*configs[:7], *configs[7])):
                raise ValueError('configs entries must be integers')
        return configs

    def _get_config(self, m, n, k, channelwise, configs):
        configs = self._normalize_configs(configs)
        key = m, n, k, channelwise, configs, self.tile_policy, cpp.get_num_sms()
        if key not in self._configs:
            quantization = 'channelwise' if channelwise else 'blockwise'
            query = getattr(cpp, f'_gemm_comm_fp8_{quantization}_gemm_rs_config')
            self._configs[key] = query(m, n, k, self.world, configs=configs, tile_policy=self.tile_policy)
        return self._configs[key]

    def _validate_output(self, out, m, n):
        if not isinstance(out, torch.Tensor) or out.device != self.device or out.dtype != torch.bfloat16:
            raise ValueError('out must be a BF16 tensor on the workspace device')
        if tuple(out.shape) != (m // self.world, n) or not out.is_contiguous():
            raise ValueError('out must be a contiguous [M/TP,N] tensor')
        if self.world > 1 and out.data_ptr() % 16:
            raise ValueError('GEMM + RS output must be 16-byte aligned')

    def reset_state(self):
        """Collectively reset epochs before 2**31 calls, outside Graph capture.

        Retire pending calls first. Buffer addresses remain stable, allowing
        existing captured graphs to be replayed after the reset.
        """
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError('reset_state requires the workspace device to be current')
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('reset_state cannot run during Graph capture')
        torch.cuda.synchronize(self.device)
        self._ready()
        for tensor in self._reset_tensors:
            tensor.zero_()
        self._ready()


def get_workspace_for_gemm_reduce_scatter(group, num_max_rows, num_max_cols, *, tile_policy='rs_aware'):
    """Allocate reusable single-host PPU0015 TP1/2/4/8 communication storage.

    Call collectively with the selected process group after setting the current
    device, outside Graph capture. Capacities bound the full GEMM output M/N;
    K and quantization are determined by each call. Column capacity is divisible by
    16. All ranks use identical capacities. No output tensor is allocated.
    """
    return GemmReduceScatterWorkspace(group, num_max_rows, num_max_cols, tile_policy=tile_policy)


def fp8_gemm_nt_reduce_scatter(lhs, rhs, out, *, workspace, configs=None):
    """Write the BF16 row shard of an NT FP8 GEMM into ``out``.

    Infer M/N/K from ``lhs[0]: [M,K]`` and ``rhs[0]: [N,K]``. FP32 scales
    select blockwise (A[M,K/128], W[ceil(N/128),K/128]) or channelwise
    (A[M,1], W[N,1]) quantization. Blockwise requires K>512 and K%128=0;
    channelwise supports K%32=0. M must be divisible by TP; local M can be
    any positive integer. ``out`` must be contiguous BF16 [M/TP,N] and
    16-byte aligned for TP>1.
    ``workspace`` owns capacity and communication state, independently of K and
    actual M/N. ``configs`` follows the public GEMM eight-element convention.
    All ranks use matching shapes, tile configurations and SM budgets.
    TP1 uses the native GEMM and rejects explicit blockwise BN192 tiles,
    which require the fused launcher's weight-scale refinement.
    The operation returns None, like the existing GEMM interfaces.
    """
    if not isinstance(workspace, GemmReduceScatterWorkspace):
        raise ValueError('workspace must be a GemmReduceScatterWorkspace')
    if torch.cuda.current_device() != workspace.device.index:
        raise RuntimeError('GEMM + RS requires the workspace device to be current')
    for name, pair in (('A', lhs), ('W', rhs)):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f'{name} requires (FP8 data, FP32 scales)')
        data, scales = pair
        if not isinstance(data, torch.Tensor) or not isinstance(scales, torch.Tensor) or data.ndim != 2:
            raise ValueError(f'{name} requires matrix data and tensor scales')
        if data.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32:
            raise ValueError(f'{name} requires FP8 E4M3 data and FP32 scales')
        if data.device != workspace.device or scales.device != workspace.device:
            raise ValueError(f'{name} operands must be on the workspace device')
        if not data.is_contiguous():
            raise ValueError(f'{name} data must be contiguous')
    m, k = lhs[0].shape
    n, rhs_k = rhs[0].shape
    if m <= 0 or m % workspace.world or n <= 0 or n % 16 or k <= 0 or k % 32 or k != rhs_k or k > 2**31 - 1:
        raise ValueError('requires positive shapes, matching K, M divisible by TP, N%16=0 and K%32=0')
    if m > workspace.num_max_rows or n > workspace.num_max_cols:
        raise ValueError('operand shape exceeds communication workspace capacity')
    channelwise = tuple(lhs[1].shape) == (m, 1) and tuple(rhs[1].shape) == (n, 1)
    scale_shapes = ((m, 1), (n, 1)) if channelwise else ((m, k // 128), ((n + 127) // 128, k // 128))
    if not channelwise and (k <= 512 or k % 128):
        raise ValueError('blockwise requires K>512 and K%128=0')
    if tuple(lhs[1].shape) != scale_shapes[0] or tuple(rhs[1].shape) != scale_shapes[1]:
        raise ValueError(f'FP8 scale shapes must be {scale_shapes}')
    if not rhs[1].is_contiguous() or (channelwise and not lhs[1].is_contiguous()):
        raise ValueError('weight and channelwise activation scales must be contiguous')
    workspace._validate_output(out, m, n)
    if workspace.world == 1:
        if configs is not None:
            configs = workspace._get_config(m, n, k, channelwise, configs)
        cpp.fp8_gemm_nt(lhs, rhs, out, configs=configs)
        return
    config = workspace._get_config(m, n, k, channelwise, configs)
    quantization = 'channelwise' if channelwise else 'blockwise'
    launch = getattr(cpp, f'_gemm_comm_fp8_{quantization}_gemm_rs')
    launch(lhs, rhs, out, workspace._state, m, workspace.rank, workspace.world, config)


def bf16_gemm_nt_reduce_scatter(lhs, rhs, out, *, workspace, configs=None):
    """Write the BF16 [M/TP,N] row shard of BF16 A[M,K] @ B[N,K].

    Each rank rounds its complete GEMM partial to native BF16 before the
    FP32 reduction across sources and final BF16 rounding. Calls and
    workspace lifetime follow ``fp8_gemm_nt_reduce_scatter``.
    """
    if not isinstance(workspace, GemmReduceScatterWorkspace):
        raise ValueError('workspace must be a GemmReduceScatterWorkspace')
    if torch.cuda.current_device() != workspace.device.index:
        raise RuntimeError('GEMM + RS requires the workspace device to be current')
    for tensor in (lhs, rhs):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.bfloat16
            or tensor.device != workspace.device
            or not tensor.is_contiguous()
            or tensor.ndim != 2
        ):
            raise ValueError('BF16 GEMM + RS requires contiguous BF16 matrices on the workspace device')
    m, k = lhs.shape
    n, rhs_k = rhs.shape
    if m <= 0 or m % workspace.world or n <= 0 or n % 16 or k <= 0 or k % 32 or k != rhs_k or k > 2**31 - 1:
        raise ValueError('requires positive shapes, matching K, M divisible by TP, N%16=0 and K%32=0')
    if m > workspace.num_max_rows or n > workspace.num_max_cols:
        raise ValueError('invalid output shard or workspace capacity')
    workspace._validate_output(out, m, n)
    configs = workspace._normalize_configs(configs)
    if workspace.world == 1:
        if configs is not None:
            configs, _ = cpp._gemm_comm_bf16_gemm_rs_config(
                m, n, k, 1, configs=configs, tile_policy=workspace.tile_policy
            )
        cpp.bf16_gemm_nt(lhs, rhs, out, configs=configs)
        return
    key = ('bf16', m, n, k, configs, workspace.tile_policy, cpp.get_num_sms())
    if key not in workspace._configs:
        workspace._configs[key] = cpp._gemm_comm_bf16_gemm_rs_config(
            m, n, k, workspace.world, configs=configs, tile_policy=workspace.tile_policy
        )
    cpp._gemm_comm_bf16_gemm_rs(
        lhs, rhs, out, workspace._state, m, workspace.rank, workspace.world, workspace._configs[key]
    )


class _Bf16GemmAGWorkspace:
    def __init__(self, group, num_max_rows, k, backend="auto", *, compute_sms=0, _epoch_slots=0):
        if not isinstance(group, dist.ProcessGroup):
            raise ValueError("group must contain the current rank")
        self.group = group
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.device = torch.device("hggc", torch.hggc.current_device())
        self.num_sms = cpp.get_num_sms()
        # Explicit CE workspaces rendezvous below with a caller-provided layout.
        if backend != "ce":
            capacities = [None] * self.world
            dist.all_gather_object(
                capacities, (num_max_rows, k, self.num_sms, backend, compute_sms), group=group
            )
            if any(c != capacities[0] for c in capacities):
                raise ValueError("workspace capacities/configurations must match on all ranks")
        if (
            self.world not in (2, 4, 8)
            or self.rank < 0
            or type(num_max_rows) is not int
            or type(k) is not int
            or not 0 < num_max_rows <= 2**31 - 1
            or not 0 < k <= 2**31 - 1
            or k % 64
        ):
            raise ValueError("requires TP2/4/8, positive int32 capacities and K%64=0")
        if backend not in ("auto", "ce"):
            raise ValueError("backend must be auto or ce")
        if self.num_sms < 2 or type(compute_sms) is not int or not 0 <= compute_sms <= self.num_sms:
            raise ValueError("invalid compute grid budget")
        self._closed = False
        self.backend, self.compute_sms = backend, compute_sms
        self.num_max_rows, self.k = num_max_rows, k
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
        self.handle = symm.rendezvous(self.buffer, group=group)
        self._views = [self.handle.get_buffer(r, (total,), torch.uint8) for r in range(self.world)]
        self._payload_addresses = [v.data_ptr() for v in self._views]
        self._flag_addresses = [p + self._flag_offset for p in self._payload_addresses]
        self._peers = torch.tensor(self._payload_addresses, device=self.device, dtype=torch.int64)
        self._flag_peers = self._peers + self._flag_offset
        self._epochs = torch.zeros(max(self.num_sms, _epoch_slots), device=self.device, dtype=torch.int64)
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
        self._resident_serial = {}
        self._weight_exchange = {}
        self._retire_during_prepare = backend == "auto"
        self._configs = {}
        self._heuristic_plans = {}
        self._native_transport = None
        self._dma_prime = None
        self._native_calls = {}
        self._finish_kernel = self.world == 8
        owned = (
            self.buffer,
            *self._views,
            self._epochs,
            self._peers,
            self._flag_peers,
            self._state,
        )
        self._owned_ranges = tuple(
            (v.data_ptr(), v.data_ptr() + v.numel() * v.element_size()) for v in owned
        )
        stream.synchronize()


    def _transport_metadata(self):
        if self._native_transport is None:
            self._native_transport = dict(
                state=self._state, epochs=self._epochs, payloads=self._payloads,
                flags=self._peer_flags,
                rank=self.rank, world=self.world, capacity=self._capacity,
                num_sms=self.num_sms, retire=self._retire_during_prepare,
                finish=self._finish_kernel,
            )
            if self.world == 8:
                self._native_transport["initialize"] = weakref.WeakMethod(self._initialize_transport)
        return self._native_transport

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
        self._owned_ranges += (_tensor_span(source),)

    def _operation(self, lhs, rhs, out, selected, chunk_rows, plan=None):
        m, n = out.shape
        # Output alignment changes resident epilogue scratch and admission.
        key = m, n, selected, chunk_rows, plan is not None, out.data_ptr() % 16 == 0
        if key in self._native_calls:
            return self._native_calls[key]
        if torch.hggc.is_current_stream_capturing():
            raise RuntimeError("warm this BF16 shape and output alignment before Graph capture")
        options = dict(
            m=m, n=n, k=self.k, rank=self.rank, world=self.world,
            num_sms=self.num_sms, state=self._state, selected=selected,
            chunk_rows=chunk_rows, local_first=plan is not None,
        )
        if plan is not None:
            options.update(route=plan["route"], vector_store=plan["vector_store"],
                           direct_local=plan["direct_local"])
            if plan["route"] == "resident":
                tile = tuple(plan["resident"])
                child = self._resident_serial_workspace(
                    (m, n, tile), split_k=plan["block_k"] == 16 and m > 8,
                )
                options.update(tile=tile, resident_state=child._state,
                               partials=child._resident_partials,
                               weight_stages=plan["weight_stages"], block_k=plan["block_k"],
                               persistent=plan["persistent"], warp_k=plan["warp_k"])
                operation = dict(options)
                cpp._gemm_comm_bf16_gemm_ag(lhs, rhs, out, operation, False)
                plan["route"] = operation["route"]
                if operation["route"] == "resident":
                    self._native_calls[key] = operation
                    return operation
                options["route"] = "ce"
            elif plan["route"] == "weight_exchange":
                exchange = self._weight_exchange.get(n)
                if exchange is None:
                    exchange = _NarrowWeightExchange(self, n)
                    self._weight_exchange[n] = exchange
                    self._owned_ranges += exchange.owned_ranges
                options.update(weights=exchange.weights._transport_metadata(),
                               outputs=exchange.outputs._transport_metadata(),
                               gathered_weights=exchange.gathered_weights,
                               matrix=exchange.matrix, send=exchange.send)
        if options.get("route", "ce") == "ce":
            options["transport"] = self._transport_metadata()
        operation = options
        self._native_calls[key] = operation
        return operation

    def _resident_serial_workspace(self, plan, *, split_k=False):
        child = self._resident_serial.get(plan)
        if child is None:
            # Each plan holds two full gathered activation phases.
            m, n, tile = plan
            epoch_slots = self.num_sms
            if tile is not None:
                bm, bn, *_ = tile
                epoch_slots = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
            child = _Bf16GemmAGWorkspace(self.group, 2 * m, self.k, "ce", _epoch_slots=epoch_slots)
            child._resident_partials = None
            if split_k:
                child._resident_partials = torch.empty((2, m, n), device=self.device, dtype=torch.float32)
                value = child._resident_partials
                child._owned_ranges += ((value.data_ptr(), value.data_ptr() + value.nbytes),)
            self._resident_serial[plan] = child
            self._owned_ranges += child._owned_ranges
        return child


    def _select_config(self, m, n, k, configs):
        key = m, n, k, configs, self.num_sms
        if key not in self._configs:
            cfg, wk = cpp._gemm_comm_bf16_gemm_ag_config(m, n, k, self.world, configs)["native_selected"]
            if self.compute_sms:
                cfg = (self.compute_sms, *cfg[1:])
            self._configs[key] = cfg, wk
        return self._configs[key]

    def _heuristic_plan(self, m, n, k):
        key = m, n, k, self.num_sms
        if key not in self._heuristic_plans:
            self._heuristic_plans[key] = cpp._gemm_comm_bf16_gemm_ag_config(m, n, k, self.world)
        return self._heuristic_plans[key]

    def selected_backend(self, m, n, k):
        return self._heuristic_plan(m, n, k)["route"] if self.backend == "auto" else "ce"

    def _child_workspaces(self):
        for child in self._resident_serial.values():
            if child is not None:
                yield child

        for plan in self._weight_exchange.values():
            yield from plan.workspaces

    def close(self):
        """Collectively close streams after all calls and captured Graphs retire."""
        if self._closed:
            return
        if (
            torch.hggc.current_device() != self.device.index
            or torch.hggc.is_current_stream_capturing()
        ):
            raise RuntimeError("close requires the current workspace device outside capture")
        torch.hggc.synchronize()
        self.handle.barrier(channel=0)
        torch.hggc.synchronize()
        self._dma_prime = None
        self._native_calls.clear()
        self._native_transport = None
        for child in self._child_workspaces():
            child.close()
        self._closed = True

    def reset_state(self):
        """Collectively reset before 2**31 invocations; retained Graphs remain valid."""
        if self._closed:
            raise RuntimeError("workspace is closed")
        if (
            torch.hggc.current_device() != self.device.index
            or torch.hggc.is_current_stream_capturing()
        ):
            raise RuntimeError("reset requires the workspace device outside capture")
        torch.hggc.synchronize()
        self.handle.barrier(channel=0)
        torch.hggc.synchronize()
        self._flags.zero_()
        self._epochs.zero_()
        self.handle.barrier(channel=0)
        torch.hggc.synchronize()
        for child in self._child_workspaces():
            child.reset_state()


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
        if mode == "bf16":
            if n is not None:
                raise ValueError("BF16 infers N from the weight; omit n")
            self._impl = _Bf16GemmAGWorkspace(group, num_max_rows, k, backend, compute_sms=compute_sms)
        elif mode in ("channelwise", "blockwise"):
            if compute_sms or (quantize and (backend != "auto" or n is None)):
                raise ValueError("BF16-input FP8 requires n and automatic resource selection")
            if not quantize and n is not None:
                raise ValueError("prequantized FP8 infers N from the weight; omit n")
            if not quantize and backend not in ("auto", "ce"):
                raise ValueError("prequantized FP8 backend must be auto or ce")
            self._impl = (_get_workspace_for_fp8_inline_quant(group, num_max_rows, n, k, mode)
                          if quantize else _Fp8GemmAGWorkspace(
                              group, num_max_rows, k, mode, backend="ce" if backend == "ce" else None))
        else:
            raise ValueError("mode must be bf16, channelwise or blockwise")
        self.group, self.rank, self.world = group, dist.get_rank(group), dist.get_world_size(group)
        self.device = torch.device("hggc", torch.hggc.current_device())
        self.num_max_rows, self.k, self.n, self.mode = num_max_rows, k, n, mode
        self.quantize = mode != "bf16" and quantize
        self.num_sms = cpp.get_num_sms()

    def close(self):
        self._impl.close()

    def reset_state(self):
        """Collectively reset epochs after retiring pending calls, outside capture."""
        self._impl.reset_state()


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
    Auto selects the resident peer-push kernel for small single-wave problems.
    Other automatic shapes use CE transfers with a readiness-aware fused GEMM.
    Omit chunk_rows to derive publication granularity from shard bytes and CU coverage.
    Warm every selected shape and output layout before Graph capture.
    """
    if isinstance(workspace, GemmAllGatherWorkspace):
        workspace = workspace._impl
    if not isinstance(workspace, _Bf16GemmAGWorkspace):
        raise ValueError("workspace must be a BF16 GemmAllGatherWorkspace")
    if workspace._closed:
        raise RuntimeError("workspace is closed")
    if torch.hggc.current_device() != workspace.device.index:
        raise RuntimeError("the workspace device must be current")
    if cpp.get_num_sms() != workspace.num_sms:
        raise RuntimeError("set the SM budget before allocating the workspace")
    for t in (lhs, rhs, out):
        if (
            not isinstance(t, torch.Tensor)
            or t.ndim != 2
            or t.device != workspace.device
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
        ):
            raise ValueError("requires contiguous BF16 matrices on the workspace device")
    m, k = lhs.shape[0] * workspace.world, lhs.shape[1]
    n = rhs.shape[0]
    if (
        not 0 < m <= workspace.num_max_rows
        or not 0 < n <= 2**31 - 1
        or n % 2
        or k != workspace.k
        or rhs.shape[1] != k
        or out.shape != (m, n)
    ):
        raise ValueError("invalid operand shapes or workspace capacity")
    _validate_storage((lhs, rhs), out, workspace._owned_ranges)
    automatic = workspace.backend == "auto" and configs is None and chunk_rows is None and not workspace.compute_sms
    plan = workspace._heuristic_plan(m, n, k) if automatic else None
    if plan is not None:
        selected, chunk_rows = plan["selected"], plan["chunk_rows"]
    else:
        if configs is not None:
            configs = GemmReduceScatterWorkspace._normalize_configs(configs)
        selected = workspace._select_config(m, n, k, configs)
        chunk_rows = 128 if chunk_rows is None else chunk_rows
    if type(chunk_rows) is not int or chunk_rows <= 0:
        raise ValueError("chunk_rows must be a positive integer")
    if out.data_ptr() % 4:
        raise ValueError("BF16 fusion requires a 4-byte-aligned output")
    operation = workspace._operation(lhs, rhs, out, selected, chunk_rows, plan)
    cpp._gemm_comm_bf16_gemm_ag(lhs, rhs, out, operation)
    if plan is not None:
        plan["route"] = operation["route"]


class _NarrowWeightExchange:
    def __init__(self, parent, n):
        self.rank, self.world = parent.rank, parent.world
        self.n, self.k = n, parent.k
        self.max_rows = parent.num_max_rows // parent.world
        create = type(parent)
        self.weights = create(parent.group, n * parent.world, self.k, backend="ce")
        self.outputs = create(parent.group, self.max_rows * parent.world, n, backend="ce")
        self.outputs._retire_during_prepare = True
        self.gathered_weights = self.weights._payloads[self.rank][:n * self.world * self.k].view(-1, self.k)
        self.matrix = torch.empty(self.max_rows * self.world * n, device=parent.device, dtype=torch.bfloat16)
        self.send = torch.empty_like(self.matrix)
        self.workspaces = (self.weights, self.outputs)
        self.owned_ranges = self.weights._owned_ranges + self.outputs._owned_ranges + tuple(
            (t.data_ptr(), t.data_ptr() + t.nbytes) for t in (self.matrix, self.send)
        )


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


def _workspace_ranges(workspace):
    allocations = []
    for plan in workspace._plans.values():
        if "_owned_ranges" not in plan:
            tensors = plan.get("owned")
            if tensors is None:
                tensors = [plan[name] for name in ("buffer", "peers", "flags", "tickets", "counts", "state")]
                tensors += list(plan.get("views", ()))
                if "carrier" in plan:
                    tensors.append(plan["stage_tickets"])
            plan["_owned_ranges"] = tuple(map(_tensor_span, tensors))
            if "carrier" in plan:
                plan["_owned_ranges"] += plan["carrier"]._owned_ranges
        allocations.extend(plan["_owned_ranges"])
    return tuple(allocations)


def _validate_inline_operands(workspace, owner, activation, weight, output):
    if owner._closed:
        raise RuntimeError("FP8 workspace is closed")
    if torch.hggc.current_device() != owner.device.index or cpp.get_num_sms() != owner.num_sms:
        raise RuntimeError("workspace device and SM budget must remain current")
    if not isinstance(weight, (tuple, list)) or len(weight) != 2:
        raise ValueError("weight must be an FP8 matrix and FP32 scales")
    m, n, k = workspace.m, workspace.n, workspace.k
    groups = 1 if workspace.channelwise else k // 128
    shapes = (
        (m // owner.world, k), (n, k),
        (n if workspace.channelwise else (n + 127) // 128, groups), (m, n),
    )
    dtypes = (torch.bfloat16, torch.float8_e4m3fn, torch.float32, torch.bfloat16)
    operands = (activation, *weight, output)
    if any(not isinstance(t, torch.Tensor) or t.device != owner.device or t.shape != shape
           or t.dtype != dtype or not t.is_contiguous()
           for t, shape, dtype in zip(operands, shapes, dtypes)):
        raise ValueError("FP8 operands must match the prepared shape, dtype, device and contiguous layout")
    _validate_storage(operands[:-1], output, workspace._owned_ranges)


def _fp8_ag_config(channelwise, m, n, k, world, configs=None, *, quantize=False):
    query = (cpp._gemm_comm_fp8_channelwise_gemm_ag_config if channelwise
             else cpp._gemm_comm_fp8_blockwise_gemm_ag_config)
    return query(m, n, k, world, configs, quantize)


def _fp8_ag_execute(channelwise, lhs, rhs, out, workspace, *, launch=True):
    execute = (cpp._gemm_comm_fp8_channelwise_gemm_ag if channelwise
               else cpp._gemm_comm_fp8_blockwise_gemm_ag)
    return execute(lhs, rhs, out, workspace, launch)


class _Fp8GemmAGWorkspace:
    def __init__(self, group, num_max_rows, k, mode="blockwise", *, copy_blocks=0,
                 chunk_rows=0, local_first=False, backend=None):
        if not isinstance(group, dist.ProcessGroup):
            raise ValueError("group must contain the current rank")
        self.group, self.rank, self.world = group, dist.get_rank(group), dist.get_world_size(group)
        self.device = torch.device("hggc", torch.hggc.current_device())
        self.num_sms = cpp.get_num_sms()
        if (self.world not in (2, 4, 8) or type(num_max_rows) is not int
                or not 0 < num_max_rows <= 2**31 - 1 or type(k) is not int
                or not 0 < k <= 2**31 - 1 or k % 128 or mode not in ("blockwise", "channelwise")):
            raise ValueError("requires TP2/4/8, positive capacities, K%128=0 and FP8 scaling mode")
        if (type(copy_blocks) is not int or not 0 <= copy_blocks <= self.num_sms
                or type(chunk_rows) is not int or chunk_rows < 0 or type(local_first) is not bool):
            raise ValueError("invalid FP8 communication geometry")
        backend = backend or ("fused" if copy_blocks or chunk_rows or local_first else "ce")
        if backend == "auto":
            backend = "ce"
        if backend not in ("fused", "ce") or (backend == "ce" and copy_blocks):
            raise ValueError("FP8 backend must be fused or ce; auto selects native CE")
        self.backend, self.copy_blocks = backend, copy_blocks
        self.chunk_rows = (chunk_rows or 128) if backend == "ce" else chunk_rows
        self.local_first = local_first
        self.num_max_rows, self.k, self.mode = num_max_rows, k, mode
        self._plans, self._closed = {}, False


    def _plan(self, m, n, scale, configs, *, ce_quantized=False):
        if self._closed:
            raise RuntimeError("workspace is closed")
        key = (m, n, tuple(scale.stride()), configs, ce_quantized)
        if key in self._plans:
            return self._plans[key]
        if torch.hggc.is_current_stream_capturing():
            raise RuntimeError("warm every shape/configuration before capture")
        import torch.distributed._symmetric_memory as symm

        cfg = _fp8_ag_config(self.mode == "channelwise", m, n, self.k, self.world, configs)["config"]
        if self.backend == "ce":
            plan = self._make_ce_plan(m, n, scale, cfg, quantized=ce_quantized)
            self._plans[key] = plan
            return plan
        groups = 1 if self.mode == "channelwise" else self.k // 128
        offset = (m * self.k + 511) // 512 * 512
        phase = (offset + m * groups * 4 + 511) // 512 * 512
        chunks = (m // self.world + self.chunk_rows - 1) // self.chunk_rows if self.chunk_rows else 1
        flagoff = phase * 2
        total = flagoff + self.world * (chunks + 1) * 128
        buffer = symm.empty(total, dtype=torch.uint8, device=self.device)
        # Complete local flag initialization before advertising the buffer.
        # Rendezvous returns after every rank has initialized its own flags.
        buffer[flagoff:].zero_()
        stream = torch.hggc.current_stream(self.device)
        stream.synchronize()
        handle = symm.rendezvous(buffer, group=self.group)
        views = [handle.get_buffer(r, (total,), torch.uint8) for r in range(self.world)]
        peers = torch.tensor([v.data_ptr() for v in views], device=self.device, dtype=torch.int64)
        flags = peers + flagoff
        tickets = torch.zeros(
            self.num_sms * 8,
            device=self.device,
            dtype=torch.int64,
        )
        counts = torch.zeros(self.world * chunks + 1, device=self.device, dtype=torch.int64)
        state = torch.tensor(
            [
                peers.data_ptr(),
                flags.data_ptr(),
                tickets.data_ptr(),
                counts.data_ptr(),
                phase,
                offset,
                scale.stride(0),
                scale.stride(1),
            ],
            device=self.device,
            dtype=torch.int64,
        )
        stream.synchronize()
        plan = dict(
            config=cfg,
            buffer=buffer,
            handle=handle,
            views=views,
            peers=peers,
            flags=flags,
            tickets=tickets,
            counts=counts,
            state=state,
            m=m,
            phase=phase,
            scale_offset=offset,
            flag_offset=flagoff,
        )
        self._plans[key] = plan
        return plan

    def close(self):
        """Collectively retire this workspace after releasing its captured Graphs."""
        if self._closed:
            return
        if torch.hggc.current_device() != self.device.index:
            raise RuntimeError("the workspace device must be current")
        if torch.hggc.is_current_stream_capturing():
            raise RuntimeError("close requires retired Graphs outside capture")
        torch.hggc.synchronize()
        for plan in self._plans.values():
            if "handle" in plan:
                plan["handle"].barrier(channel=0)
                torch.hggc.synchronize()
            plan.pop("operation", None)
            if "carrier" in plan:
                plan["carrier"].close()
        self._plans.clear()
        self._closed = True


    def _make_ce_plan(self, m, n, scale, cfg, *, quantized=False):
        import torch.distributed._symmetric_memory as symm

        carrier = _Bf16GemmAGWorkspace(self.group, m, self.k // 2, "ce")
        groups = 1 if self.mode == "channelwise" else self.k // 128
        buffer = symm.empty(m * groups, dtype=torch.float32, device=self.device)
        handle = symm.rendezvous(buffer, group=self.group)
        views = [handle.get_buffer(r, (m * groups,), torch.float32) for r in range(self.world)]
        scale_peers = torch.tensor([v.data_ptr() for v in views], device=self.device, dtype=torch.int64)
        stage_tickets = torch.zeros(self.num_sms * (8 if quantized else 1) + 1,
                                    device=self.device, dtype=torch.int64)
        state = torch.tensor([carrier._peers.data_ptr(), carrier._flag_peers.data_ptr(),
                              carrier._epoch32.data_ptr(), scale_peers.data_ptr(), carrier._capacity,
                              cfg[1], stage_tickets.data_ptr(), self.num_sms],
                             device=self.device, dtype=torch.int64)
        torch.hggc.current_stream(self.device).synchronize()
        return dict(config=cfg, buffer=buffer, handle=handle, views=views, peers=carrier._peers,
                    flags=carrier._flag_peers, tickets=carrier._epochs, counts=scale_peers,
                    state=state, carrier=carrier, stage_tickets=stage_tickets)


    def reset_state(self):
        if self._closed:
            raise RuntimeError("workspace is closed")
        if (
            torch.hggc.current_device() != self.device.index
            or torch.hggc.is_current_stream_capturing()
        ):
            raise RuntimeError("reset requires the workspace device outside capture")
        torch.hggc.synchronize()
        for p in self._plans.values():
            if self.backend == "ce":
                p["carrier"].reset_state()
                p["stage_tickets"].zero_()
                continue
            p["handle"].barrier(channel=0)
            torch.hggc.synchronize()
            p["buffer"][p["flag_offset"] :].zero_()
            p["tickets"].zero_()
            p["counts"].zero_()
            p["handle"].barrier(channel=0)
            torch.hggc.synchronize()


def _get_workspace_for_fp8_all_gather_gemm(
    group,
    num_max_rows,
    k,
    mode="blockwise",
    *,
    copy_blocks=0,
    chunk_rows=0,
    local_first=False,
    backend=None
):
    """Allocate a Graph-stable workspace; capacity is in global rows.

    The default CE transport overlaps chunk copies with a readiness-aware
    GEMM. Explicit copy geometry selects fused peer producers; backend="ce"
    selects CE directly. This interface accepts already-quantized activations.
    """
    return _Fp8GemmAGWorkspace(
        group,
        num_max_rows,
        k,
        mode,
        copy_blocks=copy_blocks,
        chunk_rows=chunk_rows,
        local_first=local_first,
        backend=backend,
    )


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
    if isinstance(workspace, GemmAllGatherWorkspace):
        workspace = workspace._impl
    if isinstance(workspace, (_InlineFp8GemmAGWorkspace,
                              _PacketFp8GemmAGWorkspace,
                              _NativeFp8GemmAGWorkspace)):
        if configs is not None:
            raise ValueError("BF16-input FP8 requires automatic configs; omit configs")
        workspace(lhs, rhs, out)
        return
    if not isinstance(workspace, _Fp8GemmAGWorkspace):
        raise ValueError("invalid FP8 workspace")
    w = workspace
    if w._closed:
        raise RuntimeError("workspace is closed")
    if torch.hggc.current_device() != w.device.index or cpp.get_num_sms() != w.num_sms:
        raise RuntimeError("workspace device and SM budget must remain current")
    if (
        not isinstance(lhs, (tuple, list))
        or len(lhs) != 2
        or not isinstance(rhs, (tuple, list))
        or len(rhs) != 2
    ):
        raise ValueError("operands must be pairs of FP8 matrices and FP32 scales")
    inputs = (*lhs, *rhs)
    for t in (*inputs, out):
        if not isinstance(t, torch.Tensor) or t.ndim != 2 or t.device != w.device:
            raise ValueError("operands must be matrices on workspace device")
    m, k = lhs[0].shape[0] * w.world, lhs[0].shape[1]
    n = rhs[0].shape[0]
    if (
        not 0 < m <= w.num_max_rows
        or k != w.k
        or not 0 < n <= 2**31 - 1
        or n % 2
        or rhs[0].shape[1] != k
        or out.shape != (m, n)
    ):
        raise ValueError("invalid FP8 operand shapes or capacity")
    for t in (lhs[0], rhs[0]):
        if t.dtype != torch.float8_e4m3fn or not t.is_contiguous():
            raise ValueError("FP8 matrices must be contiguous E4M3FN")
    groups = 1 if w.mode == "channelwise" else k // 128
    if (
        lhs[1].dtype != torch.float32
        or rhs[1].dtype != torch.float32
        or lhs[1].shape != (m // w.world, groups)
        or rhs[1].shape != ((n if w.mode == "channelwise" else (n + 127) // 128), groups)
        or not rhs[1].is_contiguous()
        or min(lhs[1].stride()) <= 0
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        raise ValueError("invalid FP8 scales or BF16 output")

    _validate_storage(inputs, out, _workspace_ranges(w))
    if configs is not None:
        configs = GemmReduceScatterWorkspace._normalize_configs(configs)
    plan = w._plan(m, n, lhs[1], configs)
    if "operation" not in plan:
        options = dict(kind="prequantized", channelwise=w.mode == "channelwise",
                       m=m, n=n, k=k, rank=w.rank, world=w.world, num_sms=w.num_sms,
                       config=plan["config"], state=plan["state"], producer_ctas=w.copy_blocks,
                       transport_kind="ce" if w.backend == "ce" else "peer",
                       chunk_rows=w.chunk_rows, local_first=w.local_first)
        if w.backend == "ce":
            options["transport"] = plan["carrier"]._transport_metadata()
        plan["operation"] = options
    _fp8_ag_execute(w.mode == "channelwise", lhs, rhs, out, plan["operation"])


_MAX_PACKET_LOCAL_ROWS = 32768


def _validate_channelwise_warp_k(config, parts):
    _, bm, bn, bk, wm, wn, _, _ = config
    if parts not in (2, 4) or bk % 128 or bk // parts < 64 or (bm // wm) * (bn // wn) * parts > 16:
        raise ValueError("channelwise warp K partitioning requires legal K tiles and at most 16 warps")


class _InlineFp8GemmAGWorkspace:
    """Quantize and publish BF16 inputs inside a fixed-shape FP8 GEMM.

    The automatic factories select dedicated peer or packed producers.
    Create collectively before capture; serialize calls and Graph replays on
    one stream and retire every Graph before closing the workspace.
    """

    def __init__(self, group, m, n, k, *, mode="channelwise", producer="peer",
                 actors=None, config=None, chunk_rows=None, _cw_tile_promotion=0,
                 _split_k_parts=1, _cw_warp_k=1, _bw_native_mma=False):
        world = group.size()
        if mode not in ("channelwise", "blockwise"):
            raise ValueError(f"unknown inline FP8 quantization mode {mode!r}")
        if producer not in ("peer", "packed"):
            raise ValueError(f"unknown inline FP8 transport {producer!r}")
        self.channelwise = mode == "channelwise"
        packed = producer == "packed"
        per_peer = not packed
        if _bw_native_mma and (self.channelwise or not packed or k < 512 or _split_k_parts > 1):
            raise ValueError("native Blockwise math requires packed producers and K >= 512")
        self.bw_native_mma = bool(_bw_native_mma)
        if type(_split_k_parts) is not int or _split_k_parts not in (1, 2, 4, 8):
            raise ValueError("split-K parts must be 1, 2, 4 or 8")
        if _split_k_parts > 1 and (self.channelwise or not packed):
            raise ValueError("automatic Blockwise split-K requires packed peer quantization")
        if self.channelwise and packed:
            raise ValueError(f"inline FP8 transport {producer!r} does not support {mode!r}")
        if _cw_tile_promotion not in (0, 1, 2) or (
                _cw_tile_promotion and (not self.channelwise or k <= 4096)):
            raise ValueError("tile-boundary promotion requires a fused long-K channelwise GEMM")
        self.cw_tile_promotion = _cw_tile_promotion

        local_rows = m // world
        rows_per_cta = 4 * ((m + 63) // 64)
        blockwise_peer = producer == "peer" and not self.channelwise
        if blockwise_peer and chunk_rows is None and local_rows * k >= 65536 and rows_per_cta < local_rows:
            chunk_rows = rows_per_cta
        row_chunks = blockwise_peer and chunk_rows is not None
        if per_peer and (k > 8192 or actors not in (None, world)):
            raise ValueError("per-peer communication requires K <= 8192 and the TP producer count")
        peer_limit = (max(128, world * min(64, (96 * 1024) // max(1, k)))
                      if self.channelwise and producer == "peer" else 128)
        native_limit = max(2048, world * (2 * 1024**2) // max(1, (world - 1) * k))
        m_limit = native_limit if _bw_native_mma else peer_limit if per_peer else 256
        if world not in (2, 4, 8) or not 0 < m <= m_limit or m % world or n <= 0 or k <= 0 or k % 512:
            raise ValueError(f"expected TP2/4/8, M <= {m_limit} divisible by TP, and K divisible by 512")
        if row_chunks:
            if (chunk_rows % 4 or not 0 < chunk_rows < local_rows
                    or world * math.ceil(local_rows / chunk_rows) > 32):
                raise ValueError("unsupported FP8 peer row chunk layout or more than 32 readiness flags")
        elif chunk_rows is not None:
            raise ValueError("chunk rows require a row-chunk transport")
        if torch.hggc.is_current_stream_capturing():
            raise RuntimeError("prepare inline FP8 views before capture")
        if _cw_warp_k != 1:
            if not self.channelwise or producer != "peer":
                raise ValueError("channelwise warp K partitioning requires dedicated peer push")
            config = _fp8_ag_config(True, m, n, k, world, config)["config"]
            _validate_channelwise_warp_k(config, _cw_warp_k)
        self.cw_warp_k = _cw_warp_k
        self.chunk_rows = chunk_rows if row_chunks else 0
        self.workspace = workspace = _get_workspace_for_fp8_all_gather_gemm(
            group, m, k, mode, backend="fused", chunk_rows=self.chunk_rows,
        )
        self.m, self.n, self.k = m, n, k
        self.rank, self.world = workspace.rank, workspace.world
        self.producer = producer
        self.split_k_parts = _split_k_parts
        self.actors = world if per_peer else workspace.num_sms if actors is None else actors
        if not 0 < self.actors <= workspace.num_sms * (8 if _bw_native_mma else 1):
            raise ValueError("invalid inline FP8 quantization CTA count")
        groups = 1 if self.channelwise else k // 128
        self.scale_template = torch.empty((local_rows, groups), dtype=torch.float32, device=workspace.device)
        self.plan = workspace._plan(m, n, self.scale_template, None)
        self.config = self.plan["config"] if config is None else config
        flags = world * math.ceil(local_rows / self.chunk_rows) if self.chunk_rows else world
        self.counts = torch.zeros(flags + 2, dtype=torch.int64, device=workspace.device)
        self.state = self.plan["state"].clone()
        self.state[3] = self.counts.data_ptr()
        if per_peer:
            self.state[7] = self.rank
        partitions = _split_k_parts
        if partitions > 1:
            bm, bn, bk = self.config[1:4]
            if n > 4096 or bk != 128 or k % (bk * partitions) or k // (bk * partitions) < self.config[6]:
                raise ValueError("CTA split-K requires a complete K tile per partition")
            self.partials = torch.empty((partitions, m, n), dtype=torch.float32, device=workspace.device)
            tiles = math.ceil(m / bm) * math.ceil(n / bn)
            self.arrivals = torch.zeros(tiles, dtype=torch.int64, device=workspace.device)
            pointers = torch.tensor([self.partials.data_ptr(), self.arrivals.data_ptr()],
                                    dtype=torch.int64, device=workspace.device)
            self.state = torch.cat((self.state, pointers))
        private = [getattr(self, name) for name in
                   ("scale_template", "counts", "state", "partials", "arrivals")
                   if hasattr(self, name)]
        self._owned_ranges = _workspace_ranges(workspace) + tuple(map(_tensor_span, private))

        self._native = dict(
            kind="peer", channelwise=self.channelwise, m=m, n=n, k=k, rank=self.rank, world=self.world,
            num_sms=workspace.num_sms, config=self.config, state=self.state,
            producer_ctas=self.actors, chunk_rows=self.chunk_rows, producer=self.producer,
            split_k_parts=self.split_k_parts,
            promotion=self.cw_tile_promotion, warp_k=self.cw_warp_k, native_mma=self.bw_native_mma,
        )

    def __call__(self, activation, weight, output):
        _validate_inline_operands(self, self.workspace, activation, weight, output)
        _fp8_ag_execute(self.channelwise, (activation, self.scale_template), weight, output, self._native)
        return output

    def close(self):
        self.workspace.close()
        self._native = None

    def reset_state(self):
        self.workspace.reset_state()
        self.counts.zero_()
        if hasattr(self, "arrivals"):
            self.arrivals.zero_()
        torch.hggc.synchronize()


class _PacketFp8GemmAGWorkspace:
    """Quantize into CE row packets and consume ready chunks in FP8 GEMM.

    The packet layout may separate code and scale planes. A prepared
    epoch orders CE transfers, and reader retirement protects reuse.
    Create collectively before capture and serialize calls on one stream."""

    def __init__(
        self,
        group,
        m,
        n,
        k,
        *,
        mode="channelwise",
        config=None,
        _packet_padding=128,
        _ce_chunk_rows,
        _rank_packet=False,
        _ce_late_wait=False,
        _scale_stripes=False,
        _ce_local_wave=False,
        _cw_tile_promotion=False,
        _cw_ce_warp_k=1,
    ):
        world = group.size()
        if mode not in ("channelwise", "blockwise"):
            raise ValueError("FP8 packet scaling mode must be channelwise or blockwise")
        self.channelwise = mode == "channelwise"
        if _cw_tile_promotion not in (0, 1, 2) or (
            _cw_tile_promotion and (not self.channelwise or k <= 4096)
        ):
            raise ValueError("tile-boundary accumulation promotion requires long-K channelwise FP8")
        self.cw_tile_promotion = _cw_tile_promotion
        k_limit = 8192 if self.channelwise or _rank_packet or _scale_stripes else 4096
        if (
            world not in (2, 4, 8)
            or m <= 0
            or m % world
            or (m // world > _MAX_PACKET_LOCAL_ROWS)
            or (n <= 0)
            or n % 2
            or (k <= 0)
            or (k > k_limit)
            or k % 512
        ):
            raise ValueError(
                f"FP8 packets require TP2/4/8, local M <= {_MAX_PACKET_LOCAL_ROWS}, even N and K512 up to {k_limit}"
            )
        if type(_ce_chunk_rows) is not int or not 0 < _ce_chunk_rows <= m // world:
            raise ValueError("copy-engine packets require valid chunk rows")
        if torch.hggc.is_current_stream_capturing():
            raise RuntimeError("prepare FP8 packet buffers before capture")
        scale_groups = 1 if self.channelwise else k // 128
        if _rank_packet:
            if m // world % 32:
                raise ValueError("FP8 activation planes require local rows divisible by 32")
            _packet_padding = 4 * scale_groups
        elif _packet_padding not in (32, 64, 128, 256) or _packet_padding < 4 * scale_groups:
            raise ValueError("FP8 packet padding must fit every FP32 scale")
        packet_bytes = k + _packet_padding
        self.group, self.world, self.rank = (group, world, torch.distributed.get_rank(group))
        self.m, self.n, self.k = (m, n, k)
        self.device = torch.device("hggc", torch.hggc.current_device())
        self.config = _fp8_ag_config(self.channelwise, m, n, k, world, config)["config"]
        if (
            config is None
            and (not self.channelwise)
            and (_rank_packet or _scale_stripes)
        ):
            self.config = (cpp.get_num_sms(), *self.config[1:])
        local_rows = m // world
        _, bm, bn, bk, wm, wn, stages, _ = self.config
        if (
            config is None
            and (not self.channelwise)
            and _rank_packet
            and (type(_ce_chunk_rows) is int)
            and (0 < _ce_chunk_rows <= local_rows)
            and local_rows % bm
        ):
            aligned_rows = 1 << min(bm, local_rows).bit_length() - 1
            row_warps = bm // wm
            if (
                local_rows % aligned_rows == 0
                and _ce_chunk_rows % aligned_rows == 0
                and (aligned_rows % row_warps == 0)
                and (aligned_rows // row_warps >= 16)
            ):
                bm = aligned_rows
                geometry = (self.config[0], bm, bn, bk, bm // row_warps, wn, stages, (0, 0, 0))
                self.config = _fp8_ag_config(False, m, n, k, world, geometry)["config"]
        _, bm, bn, bk, wm, wn, _, _ = self.config
        if _cw_ce_warp_k != 1:
            if not self.channelwise:
                raise ValueError("channelwise warp K partitioning requires a CE packet")
            _validate_channelwise_warp_k(self.config, _cw_ce_warp_k)
        self.cw_ce_warp_k = _cw_ce_warp_k
        self.rank_tail = bool(_rank_packet and local_rows % bm)
        if self.rank_tail and (self.channelwise or _ce_chunk_rows != local_rows or _ce_late_wait):
            raise ValueError("partial rank packets require a complete Blockwise owner transfer")
        if _rank_packet:
            self.packet_tile_rows = local_rows if self.rank_tail else bm
        else:
            self.packet_tile_rows = local_rows
        self.rank_packet = _rank_packet
        self.ce_late_wait = _ce_late_wait
        self.scale_stripes = _scale_stripes
        _, bm, bn, bk, wm, wn, stages, _ = self.config
        if _ce_local_wave and local_rows % bm:
            raise ValueError("local-first CE traversal requires rank-local tiles")
        self.ce_local_wave = _ce_local_wave
        default_stripe_rows = min(32, _packet_padding // 4)
        stripe_rows = math.gcd(local_rows, default_stripe_rows)
        self.scale_panel_rows = stripe_rows
        if type(_scale_stripes) is not bool or (
            _scale_stripes
            and (
                self.channelwise
                or _rank_packet
                or stripe_rows < 4
                or local_rows % stripe_rows
                or bm % stripe_rows
            )
        ):
            raise ValueError(
                "FP8 scale stripes require complete blockwise panels within packets and GEMM tiles"
            )
        if _scale_stripes and (bm // wm * (bn // wn) < 4 or bk % 128):
            raise ValueError(
                "asynchronous blockwise packet scales require native scale-producer warps and K128 tiles"
            )
        if _scale_stripes:
            valid_chunk = (
                _ce_chunk_rows == local_rows
                if local_rows < default_stripe_rows
                else stripe_rows == default_stripe_rows and _ce_chunk_rows % 32 == 0
            )
            if _packet_padding < 128 or not valid_chunk:
                raise ValueError(
                    "copy-engine scale stripes require fused preparation and complete aligned chunks"
                )
        if _ce_late_wait not in (0, 1) or (
            _ce_late_wait and (not self.channelwise and (not _rank_packet) and (not _scale_stripes))
        ):
            raise ValueError("late packet wait requires a supported copy-engine layout")
        self.transport_kind = "scale_stripes" if _scale_stripes else "tile_packet" if _rank_packet else "row_packet"

        if (
            self.rank_packet
            and (self.packet_tile_rows % 32 or _ce_chunk_rows % self.packet_tile_rows)
        ):
            raise ValueError("copy-engine rank packets require complete GEMM tiles per chunk")
        if not self.rank_packet and (not self.scale_stripes) and (_packet_padding != 128):
            raise ValueError("copy-engine row packets require 128B padding")
        self.ce_row_unit = 32 if self.rank_packet else 1
        carrier_columns = packet_bytes // 2 * self.ce_row_unit
        carrier = _Bf16GemmAGWorkspace(group, m // self.ce_row_unit, carrier_columns, "ce")
        self.copy_engine = carrier
        self.chunk_rows = _ce_chunk_rows
        self.full_packet = carrier.buffer[: m * packet_bytes].view(m, packet_bytes)
        self.local_packet = self.full_packet.narrow(0, self.rank * local_rows, local_rows)
        self.local_packet.zero_()
        if self.rank_packet:
            self.activation = self._activation_views(self.full_packet[: self.packet_tile_rows], scale_groups)
            self.local_activation = self._activation_views(
                self.local_packet[: self.packet_tile_rows], scale_groups
            )
            self.scale_peers = carrier._peers + self.packet_tile_rows * k
        else:
            self.activation = self._activation_views(self.full_packet, scale_groups)
            self.local_activation = self._activation_views(self.local_packet, scale_groups)
            self.scale_peers = carrier._peers + k
        self.state = torch.tensor(
            [
                carrier._peers.data_ptr(),
                carrier._flag_peers.data_ptr(),
                carrier._epoch32.data_ptr(),
                self.scale_peers.data_ptr(),
                carrier._capacity,
                0,
                0,
                carrier.num_sms,
            ],
            dtype=torch.int64,
            device=self.device,
        )
        copy_rows = local_rows // self.ce_row_unit
        self.send_packet = self.local_packet.view(torch.bfloat16).view(-1, carrier_columns)
        self._owned_ranges = carrier._owned_ranges + tuple(map(_tensor_span, (self.scale_peers, self.state)))

        self._native = dict(
            kind="packet", channelwise=self.channelwise, m=m, n=n, k=k, rank=self.rank, world=world,
            num_sms=carrier.num_sms, config=self.config, state=self.state,
            transport=carrier._transport_metadata(), codes=self.local_activation[0],
            scales=self.local_activation[1], packet=self.local_packet, send=self.send_packet,
            transport_kind=self.transport_kind, chunk_rows=self.chunk_rows, local_first=True,
            ce_late_wait=self.ce_late_wait, local_wave=self.ce_local_wave,
            promotion=self.cw_tile_promotion, warp_k=self.cw_ce_warp_k,
        )

    def _activation_views(self, packet, scale_groups):
        if self.rank_packet:
            rows = min(self.packet_tile_rows, packet.size(0))
            codes_bytes = rows * self.k
            flat = packet.view(-1)
            return (
                flat[:codes_bytes].view(torch.float8_e4m3fn).view(rows, self.k),
                flat[codes_bytes:].view(torch.float32).view(scale_groups, rows).T,
            )
        return (
            packet.view(torch.float8_e4m3fn)[:, : self.k],
            packet.view(torch.float32)[:, self.k // 4 : self.k // 4 + scale_groups],
        )


    def __call__(self, activation, weight, output):
        _validate_inline_operands(self, self.copy_engine, activation, weight, output)
        return _fp8_ag_execute(self.channelwise, (activation, self.local_activation[1]),
                               weight, output, self._native)

    def close(self):
        self.copy_engine.close()
        self._native = None

    def reset_state(self):
        self.copy_engine.reset_state()


class _NativeFp8GemmAGWorkspace:
    """Quantize into a CE activation buffer for the native GEMM layout."""

    def __init__(self, group, m, n, k, *, mode, chunk_rows, config=None, _bulk_scale_push=False):
        world = group.size()
        if (
            mode not in ("channelwise", "blockwise")
            or world not in (2, 4, 8)
            or m % world
            or (not 0 < chunk_rows <= m // world)
            or (n <= 0)
            or n % 2
            or (not 0 < k <= 8192)
            or k % 512
        ):
            raise ValueError("native FP8 CE requires TP2/4/8, valid row chunks, and K divisible by 512")
        if torch.hggc.is_current_stream_capturing():
            raise RuntimeError("prepare native FP8 CE buffers before capture")
        rows = m // world
        groups = 1 if mode == "channelwise" else k // 128
        if rows * (k + 4 * groups) > 2**31 - 1:
            raise ValueError("local FP8 payload exceeds int32 kernel indexing")
        if _bulk_scale_push and mode != "blockwise":
            raise ValueError("bulk scale push requires native Blockwise overlap")
        self.workspace = _get_workspace_for_fp8_all_gather_gemm(
            group, m, k, mode, backend="ce", chunk_rows=chunk_rows
        )
        self.rows, self.chunk_rows, self.k = (rows, chunk_rows, k)
        self.m, self.n = m, n
        self.channelwise = mode == "channelwise"
        rank = self.workspace.rank
        template = torch.empty((self.rows, groups), device=self.workspace.device, dtype=torch.float32)
        self.plan = self.workspace._plan(m, n, template, config, ce_quantized=True)
        self.carrier = self.plan["carrier"]
        self.bulk_scale_push = bool(_bulk_scale_push)
        self.data = self.carrier.buffer[: m * k].view(torch.float8_e4m3fn).view(m, k)
        self.scales = self.plan["buffer"].view(groups, m).T
        self.activation = (self.data, self.scales)
        self.local = slice(rank * self.rows, (rank + 1) * self.rows)
        self.local_data = self.data[self.local]
        self.local_scales = self.scales[self.local]
        self._owned_ranges = _workspace_ranges(self.workspace)

        self._native = dict(
            kind="native", channelwise=self.channelwise, m=m, n=n, k=k, rank=rank, world=world,
            num_sms=self.workspace.num_sms, config=self.plan["config"], state=self.plan["state"],
            transport=self.carrier._transport_metadata(), codes=self.local_data,
            scales=self.local_scales, bulk_scales=self.bulk_scale_push,
            transport_kind="ce", chunk_rows=self.chunk_rows, local_first=True,
        )

    def __call__(self, activation, weight, output):
        _validate_inline_operands(self, self.workspace, activation, weight, output)
        return _fp8_ag_execute(self.channelwise, (activation, self.local_scales),
                               weight, output, self._native)

    def close(self):
        self.workspace.close()
        self._native = None

    def reset_state(self):
        self.workspace.reset_state()


def _get_workspace_for_fp8_inline_quant(group, m, n, k, mode):
    world = group.size()
    label = mode.capitalize()
    if world not in (2, 4, 8) or m <= 0 or m % world or n <= 0 or n % 2:
        raise ValueError(f"native {label} FP8 requires TP2/4/8, divisible M and even N")
    if not 0 < k <= 8192 or k % 512:
        raise ValueError(f"native {label} FP8 requires K divisible by 512 and at most 8192")

    options = _fp8_ag_config(mode == "channelwise", m, n, k, world, quantize=True)
    kind = options.pop("family")

    # Every automatic path uses peer transport and has one construction site.
    # Tile tuning cannot accidentally select a standalone collective fallback.
    options = dict(mode=mode, **options)
    if kind == "peer":
        return _InlineFp8GemmAGWorkspace(group, m, n, k, **options)
    if kind == "packet":
        return _PacketFp8GemmAGWorkspace(
            group, m, n, k, **options,
        )
    if kind == "native":
        return _NativeFp8GemmAGWorkspace(
            group, m, n, k, **options,
        )
    raise ValueError(f"unknown FP8 dispatch family {kind!r}")
