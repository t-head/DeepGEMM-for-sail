"""Public MegaMoE API and symmetric-buffer management."""

from __future__ import annotations

import os
import warnings
import types
import weakref
from typing import Optional, Tuple, Union

import torch
import torch.distributed as dist

from .. import _C
from ..utils.math import align, ceil_div


def _mega_moe_staged_env_enabled() -> bool:
    return (
        os.environ.get('DG_MEGAMOE_STAGED') == '1'
        or os.environ.get('DG_MEGAMOE_FP4_STAGED') == '1'
    )


def _mega_moe_staged_agree_reason(group, num_ranks, local_reason):
    if num_ranks == 1:
        return local_reason
    gathered = [None] * num_ranks
    dist.all_gather_object(gathered, local_reason, group=group)
    for reason in gathered:
        if reason:
            return reason
    return None


def _mega_moe_staged_dispatch_reason(sym_buffer, num_tokens, activation, activation_clamp, fast_math, has_replicas=False):
    if os.environ.get('DG_MEGAMOE_FP4_PREFER_STAGED') == '0':
        return 'DG_MEGAMOE_FP4_PREFER_STAGED=0'
    if not _mega_moe_staged_env_enabled():
        return 'DG_MEGAMOE_STAGED=1 or DG_MEGAMOE_FP4_STAGED=1 is not enabled'
    if sym_buffer.mma_type != 'fp4xfp4':
        return 'requires fp4xfp4 workspace'
    reason = _C.mega_moe_staged_support_reason(
        sym_buffer.num_ranks,
        sym_buffer.num_experts // sym_buffer.num_ranks,
        sym_buffer.num_topk,
        sym_buffer.hidden,
        sym_buffer.intermediate_hidden,
        sym_buffer.num_max_tokens_per_rank,
        activation,
        activation_clamp,
        fast_math,
        has_replicas)
    if reason:
        return reason
    return _C.mega_moe_staged_schedule_reason(
        num_tokens,
        sym_buffer.num_experts // sym_buffer.num_ranks,
        sym_buffer.num_topk,
        sym_buffer.num_ranks)


__all__ = [
    "SymmBuffer", "get_symm_buffer_for_mega_moe", "transform_weights_for_mega_moe",
    "fp4_fp4_mega_moe", "mega_moe_pre_dispatch", "get_fp4_decode_status",
    "set_mega_moe_phase_config",
    "transform_weights_for_fp8_mega_moe", "transform_weights_for_w4a16_mega_moe",
    "fp8_fp8_mega_moe", "bf16_fp4_mega_moe",
    "transform_weights_for_w4a8_mega_moe", "fp8_fp4_mega_moe",
    "int8_int8_mega_moe",
]


def set_mega_moe_phase_config(phase: int = 0, l2_sms: int = 0) -> None:
    """Select a W4A4 launch phase for this thread. Zero restores the full path.

    After pre-dispatch, all EP ranks must enqueue 7 (L1), 8 (scatter and
    sync), then 4 (reduce) with matching arguments on the same workspace.
    Only phase 8 takes a positive l2_sms: it scales the occupancy-based CTA
    grid, not a reservation of physical CUs. Phases 7 and 4 ignore set_num_sms().
    Keep buffers alive and order streams through reduction before reading y.

    Restore phase 0 in finally. This does not reset workspace generation or
    readiness tags. After interruption, finish the sequence on all ranks or
    quiesce outstanding work and collectively recreate the workspace.
    """
    _C.set_mega_moe_phase_config(phase=phase, l2_sms=l2_sms)

def _normalize_activation(activation: str) -> str:
    if activation not in ('swiglu', 'swiglu_step', 'situ', 'swiglu_oai'):
        raise ValueError(f'Unsupported MegaMoE activation: {activation}')
    return activation


def _normalize_mma_type(mma_type: str) -> str:
    return 'fp4xfp4' if mma_type == 'mxfp4xmxfp4' else mma_type


class SymmBuffer:
    """Symmetric workspace for the supported PPU MegaMoE precisions.

    mma_type='fp4xfp4' (also 'mxfp4xmxfp4') selects W4A4; 'fp8xfp4' selects W4A8.
    'int8xint8' selects SM80 INT8 with one FP32 scale per token.
    'bf16xfp4' selects W4A16; 'fp8xfp8' selects W8A8, with
    quantization='channelwise' (default) or 'blockwise'. intermediate_hidden is I.

    Select the HGGC device before construction. base shares storage and
    staging capacities; every view must fit the allocation.
    Construct views before execution or graph capture. Run MegaMoE forwards serially
    on each device and in the same order on all ranks. Keep pre-dispatch and compute on one stream.
    Each compute call selects its activation within the precision's supported
    set; the allocation can be reused across those activations. Retain the
    workspace, weights and output until execution and Graph replays complete.

    x is the FP4 dispatch view in [token, hidden/2] order. Source scales are in
    x_sf[0, 0] for W4A4 and x_sf[0, 0, 0] for INT8. W4A8 exposes E4M3 x [token, hidden]
    and FP32 x_sf [token, 1], as does FP8 channelwise. FP8 blockwise has one
    input scale per 128 elements. W4A16 exposes BF16 x and an empty x_sf view.
    INT8 exposes x [token, hidden] and one FP32 scale per source token.
    INT8 copy streams/events are created with the allocation, shared by aliases,
    and released with the last allocation owner after execution and Graphs retire.
    """

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'fp4xfp4',
                 activation: str = 'swiglu',
                 base: Optional['SymmBuffer'] = None,
                 *, quantization: Optional[str] = None):
        mma_type = _normalize_mma_type(mma_type)
        if mma_type == 'fp8xfp8':
            quantization = 'channelwise' if quantization is None else quantization
            if quantization not in ('channelwise', 'blockwise'):
                raise ValueError("FP8 quantization must be 'channelwise' or 'blockwise'")
        elif quantization is not None:
            raise ValueError('quantization applies only to fp8xfp8 workspaces')
        # Keep the original positional constructor and W4A4 staging contract.
        num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_mega_moe())
        if base is not None:
            if (not isinstance(base, SymmBuffer) or base.mma_type != mma_type
                    or base.quantization != quantization):
                raise ValueError('base must use the same MegaMoE mma_type and quantization')
            base._check_live()
            if base.group is not group or base.buffer.device.index != torch.cuda.current_device():
                raise ValueError('base must be a live MegaMoE workspace on the same group and device')

        # Init
        activation = _normalize_activation(activation)
        self.group = group
        self.num_ranks = group.size()
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.quantization = quantization
        self.activation = activation

        # Allocate or reuse a symmetric buffer
        self.staging_config = (num_experts, num_max_tokens_per_rank, hidden)
        size_args = (
            self.num_ranks, num_experts,
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden,
            mma_type, activation,
            num_shared_experts,
        )
        if base is not None:
            self.staging_config = base.staging_config
            size_args += (self.staging_config,)
        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            *size_args, quantization=quantization)
        if base is None:
            if self.num_ranks > 1:
                import torch.distributed._symmetric_memory as symm_mem
            allocator = torch if self.num_ranks == 1 else symm_mem
            self.buffer = allocator.empty(num_bytes, dtype=torch.uint8, device='cuda')
            self.handle = (
                types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                if self.num_ranks == 1
                else symm_mem.rendezvous(self.buffer, group=group)
            )
            self.buffer.zero_()
            self.group.barrier()
            torch.cuda.synchronize()
        else:
            if num_bytes > base.buffer.nbytes:
                raise ValueError(f'MegaMoE view needs {num_bytes} bytes, but base has {base.buffer.nbytes}')
            self.buffer = base.buffer
            self.handle = base.handle

        self.staged_peer_bases = None
        self.staged_sym = None
        self.staged_scratch = None
        self.staged_fallback_reason = None
        if mma_type == 'fp4xfp4' and _mega_moe_staged_env_enabled():
            if base is None:
                dg_ptrs = list(self.handle.buffer_ptrs)
                dg_reason = None
                if len(dg_ptrs) != self.num_ranks or any(int(ptr) == 0 for ptr in dg_ptrs):
                    dg_reason = 'symmetric peer pointer table is incomplete or contains null addresses'
                dg_reason = _mega_moe_staged_agree_reason(group, self.num_ranks, dg_reason)
                if dg_reason:
                    raise RuntimeError(dg_reason)
            if base is not None:
                self.staged_peer_bases = getattr(base, 'staged_peer_bases', None)
                self.staged_sym = getattr(base, 'staged_sym', None)
                self.staged_scratch = getattr(base, 'staged_scratch', None)
                self.staged_fallback_reason = getattr(base, 'staged_fallback_reason', None)
                if self.staged_sym is None and self.staged_fallback_reason is None:
                    self.staged_fallback_reason = 'base workspace has no staged workspace'
            else:
                reason = _C.mega_moe_staged_support_reason(
                    self.num_ranks, num_experts // self.num_ranks, num_topk,
                    hidden, intermediate_hidden, num_max_tokens_per_rank,
                    'swiglu', 10.0, True, False)
                reason = _mega_moe_staged_agree_reason(group, self.num_ranks, reason)
                if reason:
                    self.staged_fallback_reason = reason
                else:
                    sym_bytes, scratch_total, cr_off, cr_end = _C.mega_moe_staged_workspace_sizes(
                        self.num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                        hidden, intermediate_hidden)
                    if self.num_ranks > 1:
                        import torch.distributed._symmetric_memory as symm_mem
                        staged_sym = symm_mem.empty(sym_bytes, dtype=torch.uint8, device='cuda')
                        sym_handle = symm_mem.rendezvous(staged_sym, group=group)
                        staged_sym.zero_()
                        self.group.barrier()
                        torch.cuda.synchronize()
                        ptrs = list(sym_handle.buffer_ptrs)
                    else:
                        staged_sym = torch.zeros(sym_bytes, dtype=torch.uint8, device='cuda')
                        ptrs = [staged_sym.data_ptr()]
                    local_reason = None
                    if len(ptrs) != self.num_ranks or any(int(ptr) == 0 for ptr in ptrs):
                        local_reason = 'symmetric peer pointer table unavailable'
                    local_reason = _mega_moe_staged_agree_reason(group, self.num_ranks, local_reason)
                    if local_reason:
                        self.staged_fallback_reason = local_reason
                    else:
                        self.staged_sym = staged_sym
                        self.staged_peer_bases = torch.tensor(
                            ptrs + [0] * (64 - len(ptrs)), dtype=torch.uint64, device=self.staged_sym.device)
                        self.staged_scratch = torch.empty(
                            scratch_total, dtype=torch.uint8, device=self.staged_sym.device)
                        if cr_end > cr_off:
                            self.staged_scratch[cr_off:cr_end].zero_()
                        torch.cuda.synchronize()

        # Create input buffer views
        if mma_type in ('fp4xfp4', 'int8xint8'):
            (self.x, self.x_sf,
             self.topk_idx, self.topk_weights,
             self.l1_acts, self.l1_acts_sf,
             self.l2_acts, self.l2_acts_sf) = slice_input_buffers(self.buffer)
        else:
            (self.x, self.x_sf,
             self.topk_idx, self.topk_weights) = slice_input_buffers(self.buffer, self.handle.buffer_ptrs, group.rank())
        self.x._mega_moe_buffer = weakref.ref(self)

    def _check_live(self) -> None:
        if self.buffer is None or self.handle is None or self.group is None:
            raise ValueError('MegaMoE workspace has been destroyed')

    def destroy(self):
        """Release this alias after synchronizing users and retiring its Graphs."""
        if self.buffer is None:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SymmBuffer cannot be destroyed during graph capture")
        self.handle = self.buffer = self.group = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        if self.mma_type in ('fp4xfp4', 'int8xint8'):
            self.l1_acts = self.l1_acts_sf = self.l2_acts = self.l2_acts_sf = None


def get_symm_buffer_for_mega_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int = 0,
    use_fp8_dispatch: Union[bool, None] = None,
    mma_type: str = "fp4xfp4",
    activation: str = "swiglu",
    *,
    quantization: Optional[str] = None,
) -> SymmBuffer:
    """Create the PPU workspace with native MegaMoE dimensions.

    The workspace is filled by mega_moe_pre_dispatch and consumed by
    the corresponding complete compute entry. MMA modes are 'fp4xfp4' (alias 'mxfp4xmxfp4'),
    'int8xint8', 'fp8xfp4', 'bf16xfp4' and 'fp8xfp8'. Only fp8xfp8 accepts quantization,
    selecting channelwise (default) or blockwise scales.
    """
    if use_fp8_dispatch is not None:
        assert use_fp8_dispatch == (mma_type.split('x')[0] == 'fp8')
        warnings.warn(
            f'`use_fp8_dispatch` will be deprecated in the future, please use `mma_type`',
            DeprecationWarning, stacklevel=3
        )
    return SymmBuffer(
        group, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, num_shared_experts,
        mma_type=mma_type, activation=activation, quantization=quantization)


def transform_weights_for_mega_moe(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    activation: str = "swiglu",
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Prepare raw MXFP4 or INT8 weights once at load time, selected by dtype.

    MXFP4 uses uint8 packed weights [E,2*I,H/2] / [E,H,I/2] and raw uint8
    UE8M0 scales with one scale per 32 elements. L1 gate/up rows interleave
    one by one, and both scales become packed uint16 N-major.
    INT8 uses int8 weights [E,2*I,H] / [E,H,I] and FP32 per-output-channel
    scales [E,2*I] / [E,H]. SM80 interleaves L1 weights and scales in groups
    of four. L2 weights are unchanged in both formats.
    Pass raw [gate...][up...] L1 rows; do not transform prepared pairs twice.
    Transform independently allocated master and replica banks separately.
    """
    _normalize_activation(activation)

    def validate_pair(name, pair):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError(f'{name} must be a (weight, scale) pair')
        weight, sf = pair
        if not isinstance(weight, torch.Tensor) or not isinstance(sf, torch.Tensor):
            raise TypeError(f'{name} weight and scale must both be tensors')
        if weight.dtype not in (torch.int8, torch.uint8):
            raise TypeError(f'{name} requires int8 weights or uint8 packed MXFP4 weights')
        int8 = weight.dtype == torch.int8
        if weight.ndim != 3 or sf.ndim != (2 if int8 else 3):
            raise ValueError(f'{name} has an invalid weight or scale rank')
        if sf.dtype != (torch.float32 if int8 else torch.uint8):
            raise TypeError(f'{name} requires FP32 channel scales for INT8 or raw uint8 scales for MXFP4')
        if weight.device != sf.device:
            raise ValueError(f'{name} weight and scale must be on the same device')
        if not weight.is_contiguous() or not sf.is_contiguous():
            raise ValueError(f'{name} weight and scale must use contiguous raw layouts')
        experts, n, packed_k = weight.shape
        if min(experts, n, packed_k) <= 0:
            raise ValueError(f'{name} dimensions must be positive')
        expected_sf_shape = (experts, n) if int8 else (experts, n, ceil_div(packed_k, 16))
        if tuple(sf.shape) != expected_sf_shape:
            raise ValueError(f'{name} scale shape must be {expected_sf_shape}, got {tuple(sf.shape)}')
        return weight, sf

    w1, s1 = validate_pair('l1_weights', l1_weights)
    w2, s2 = validate_pair('l2_weights', l2_weights)
    if w1.dtype != w2.dtype or w1.device != w2.device:
        raise ValueError('L1 and L2 MegaMoE weights must have the same dtype and device')
    int8 = w1.dtype == torch.int8
    packing = 1 if int8 else 2
    hidden, intermediate = w1.shape[2] * packing, w2.shape[2] * packing
    if w1.shape[0] != w2.shape[0] or w1.shape[1] != 2 * intermediate or w2.shape[1] != hidden:
        raise ValueError('L1 and L2 MegaMoE weight shapes must agree')
    if hidden < (2048 if int8 else 1024) or hidden % 512 or intermediate % (256 if int8 else 64):
        raise ValueError('Unsupported MegaMoE hidden or intermediate dimension')
    if int8:
        if torch.cuda.get_device_capability(w1.device) != (8, 0):
            raise ValueError('INT8 MegaMoE requires SM80')
        return (_C.preprocess_weights_and_scales(_C.PreprocessMode.INT8, True, w1, s1),
                (w2, s2))
    return (_C.preprocess_mxfp4_weight_for_act_and_quant_fusing(w1, s1),
            (w2, _C.preprocess_mxfp4_scales(s2)))


def mega_moe_pre_dispatch(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    buf_x: torch.Tensor,
    buf_x_sf: torch.Tensor,
    buf_topk_idx: torch.Tensor,
    buf_topk_weights: torch.Tensor,
    num_tokens: int,
    group_size: int = 32,
    mma_type: str = "fp4xfp4",
    *,
    prequant_x_sf: Optional[torch.Tensor] = None,
    topk_scale: float = 1.0,
) -> None:
    """Prepare BF16 inputs and routes for the selected precision workspace.

    Pass the four original views of one live SymmBuffer, as in SGLang.
    num_tokens must match x.shape[0]. MXFP4 requires group_size=32 and INT8 requires 0;
    other precisions use the quantization granularity fixed by their workspace.
    Input expert IDs can be int32 or int64. The workspace stores them as int64.
    Valid physical expert IDs must be distinct within each token.

    For MXFP4 only, supplying `prequant_x_sf` requires the caller to populate
    `buf_x[:num_tokens]` with matching packed MXFP4 activations before this call.
    Pre-dispatch then leaves that payload unchanged and does not read BF16 values
    from `x` (which must still satisfy the input tensor contract). Supply contiguous
    E8M0 scales on the workspace device, with a 16-byte-aligned start for nonempty
    input: uint8 [num_tokens, hidden / 32] or packed uint16 [num_tokens, hidden / 64].
    `topk_scale` scales valid route weights as they are staged; non-default values
    are supported by MXFP4 and INT8 workspaces only.

    W4A4 and INT8 can also consume inputs staged directly in the workspace.
    Every rank must call compute once per forward, including ranks with zero tokens.
    In Stage 1, sources push route slots, counts and scales. Destinations pull quantized tokens.
    """
    _C.mega_moe_pre_dispatch(
        x, topk_idx, topk_weights,
        buf_x, buf_x_sf, buf_topk_idx, buf_topk_weights,
        num_tokens, group_size, _normalize_mma_type(mma_type),
        prequant_x_sf=prequant_x_sf,
        topk_scale=topk_scale)


def _shared_expert_forward(
    x: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    activation_clamp: Optional[float],
) -> torch.Tensor:
    import deep_gemm

    def quant(t: torch.Tensor):
        xf = t.float()
        peak = xf.abs().amax(dim=-1, keepdim=True)
        sf = (peak * (1.0 / 448.0)).to(torch.float32)
        inv = torch.where(sf > 0, 1.0 / sf, torch.zeros_like(sf))
        return (xf * inv).to(torch.float8_e4m3fn).contiguous(), sf.contiguous()

    w1, sf1 = l1_weights
    w2, sf2 = l2_weights
    rows, hidden = x.shape
    inter = int(w2.shape[1])
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if rows == 0:
        return out
    q, s = quant(x.contiguous())
    gu = torch.empty((rows, 2 * inter), dtype=torch.bfloat16, device=x.device)
    deep_gemm.gemm_fp8_fp8_bf16_nt((q, s), (w1, sf1.reshape(2 * inter, 1)), gu)
    limit = float(activation_clamp) if (activation_clamp is not None and activation_clamp > 0) else None
    gate = gu[:, :inter].float()
    up = gu[:, inter:].float()
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
    q2, s2 = quant(act)
    deep_gemm.gemm_fp8_fp8_bf16_nt((q2, s2), (w2, sf2.reshape(hidden, 1)), out)
    return out


def get_fp4_decode_status() -> str:
    return _C.get_fp4_decode_status()


def fp4_fp4_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: SymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    recipe: Tuple[int, int, int] = (1, 1, 32),
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    *,
    l1_weights_replicas: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    l2_weights_replicas: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    situ_beta: Optional[float] = 4.0,
    situ_linear_beta: Optional[float] = 25.0,
    activation_alpha: Optional[float] = None,
    shared_expert_output: Optional[torch.Tensor] = None,
    shared_expert_stream: Optional[torch.cuda.Stream] = None,
    shared_l1_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    shared_l2_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    shared_x: Optional[torch.Tensor] = None,
    shared_out: Optional[torch.Tensor] = None,
) -> None:
    """Run W4A4 MegaMoE on the staged workspace inputs.

    y must be contiguous BF16 [num_tokens, hidden] on the buffer device.
    Unused output rows have invalid routes and produce zeros.
    activation supports 'swiglu', 'swiglu_step', 'situ' and 'swiglu_oai'.
    SwiGLU clamps gate before SiLU; SwiGLU-Step clamps SiLU(gate). Both clamp up
    symmetrically. None or +inf disables clamping; zero is a real threshold.
    SiTU requires positive finite situ_beta and no clamp; beta defaults to 4
    and linear_beta defaults to 25, matching main.
    situ_linear_beta=None disables up softcap; a provided value must be positive and finite.
    OAI uses gate * sigmoid(alpha * gate) * (up + 1), after gate/up clamping.
    activation_alpha is OAI-only, defaults to 1.702, and must be positive finite.
    All activations consume FP32 accumulators before MXFP4 quantization.
    fast_math selects reciprocal-based SiTU division versus regular FP32
    division. Sigmoid and tanh always use native PPU instructions.
    cumulative_local_expert_recv_stats is an optional HGGC int32 vector with
    one entry per local physical expert. Each call adds valid routed assignments
    from every rank, including zero-weight assignments. The caller initializes
    these cumulative counters; the library never resets them.
    UltraEP may pass separate L1/L2 replica weight pairs together. Local physical
    expert IDs index masters first, then replicas; num_experts includes both.
    Without replica pairs, l1_weights and l2_weights contain all physical experts.
    Transform each bank once; forward reads both allocations without concatenation.
    Callers must retain all weight banks and the optional statistics tensor until HGGC
    execution completes, including every replay of a captured Graph.
    """
    if not isinstance(sym_buffer, SymmBuffer) or sym_buffer.mma_type != 'fp4xfp4':
        raise ValueError("fp4_fp4_mega_moe requires SymmBuffer(mma_type='fp4xfp4')")
    activation = _normalize_activation(activation)
    if not isinstance(y, torch.Tensor) or y.ndim != 2 or y.shape[1] != sym_buffer.hidden:
        raise ValueError(f'output must have shape [tokens, workspace hidden={sym_buffer.hidden}]')
    if (not isinstance(l1_weights, (tuple, list)) or len(l1_weights) != 2
            or not isinstance(l1_weights[0], torch.Tensor) or l1_weights[0].ndim != 3
            or l1_weights[0].shape[1] != 2 * sym_buffer.intermediate_hidden):
        raise ValueError(f'l1_weights must match workspace intermediate_hidden={sym_buffer.intermediate_hidden}')
    if shared_out is not None:
        if (not isinstance(shared_out, torch.Tensor) or shared_out.dtype != torch.bfloat16 or
                shared_out.device != y.device or not shared_out.is_contiguous() or
                shared_out.shape != y.shape):
            raise ValueError('shared_out must be contiguous BF16 with the same shape and device as y')
    # Match main's SiTU defaults while retaining None as the up-softcap extension.
    if activation != 'situ':
        situ_beta = None if situ_beta == 4.0 else situ_beta
        situ_linear_beta = None if situ_linear_beta == 25.0 else situ_linear_beta
    if (shared_l1_weights is None) != (shared_l2_weights is None):
        raise ValueError("provide both shared weight banks")
    if shared_l1_weights is not None:
        if shared_expert_output is not None:
            raise ValueError("shared weight banks are exclusive with shared_expert_output")
        if shared_x is None:
            raise ValueError("shared weight banks require shared_x with the BF16 token input")
        if shared_x.shape != y.shape or shared_x.device != y.device or shared_x.dtype != torch.bfloat16:
            raise ValueError("shared_x must be BF16 [tokens, hidden] on y.device")
        shared_expert_output = _shared_expert_forward(
            shared_x, shared_l1_weights, shared_l2_weights, activation_clamp)
    if shared_out is not None and shared_expert_output is not None:
        raise ValueError("shared_out and shared_expert_output are mutually exclusive")
    if shared_expert_output is not None:
        if (shared_expert_output.shape != y.shape or shared_expert_output.device != y.device
                or shared_expert_output.dtype != torch.bfloat16):
            raise ValueError("shared_expert_output must be contiguous BF16 [tokens, hidden] on y.device")
        if shared_expert_stream is not None:
            torch.cuda.current_stream(y.device).wait_stream(shared_expert_stream)
        if not shared_expert_output.is_contiguous() or (
                y.shape[0] > 0 and shared_expert_output.data_ptr() % 64):
            shared_expert_output = shared_expert_output.contiguous().clone()
    staged_shared = shared_out if shared_out is not None else shared_expert_output
    args = (
        y, l1_weights, l2_weights, cumulative_local_expert_recv_stats, sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank, sym_buffer.num_experts, sym_buffer.num_topk,
        tuple(recipe), activation, activation_clamp, fast_math,
        situ_beta, situ_linear_beta, activation_alpha,
        l1_weights_replicas, l2_weights_replicas,
        sym_buffer.staging_config)
    has_replicas = l1_weights_replicas is not None or l2_weights_replicas is not None
    staged_reason = _mega_moe_staged_dispatch_reason(
        sym_buffer, y.shape[0], activation, activation_clamp, fast_math, has_replicas)
    staged_workspace = (
        sym_buffer.staged_peer_bases is not None and
        sym_buffer.staged_scratch is not None)
    if not staged_reason and not staged_workspace:
        staged_reason = sym_buffer.staged_fallback_reason or 'staged workspace is not allocated'
    if not staged_reason:
        if staged_shared is not None:
            _C.fp4_fp4_mega_moe_staged_shared(
                *args, sym_buffer.staged_peer_bases, sym_buffer.staged_scratch, staged_shared)
        else:
            _C.fp4_fp4_mega_moe_staged(
                *args, sym_buffer.staged_peer_bases, sym_buffer.staged_scratch)
    else:
        used_decode = _C.fp4_fp4_mega_moe(*args, shared_expert_output)
        if shared_expert_output is not None and not used_decode:
            y.add_(shared_expert_output)
        if shared_out is not None:
            y.add_(shared_out)


def int8_int8_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: SymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    recipe: Tuple[int, int, int] = (1, 1, 0),
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    *,
    situ_beta: Optional[float] = 4.0,
    situ_linear_beta: Optional[float] = 25.0,
    activation_alpha: Optional[float] = None,
) -> None:
    """Run the complete native INT8 MoE through the C++ multi-stage implementation.

    Weights are contiguous int8 [local_experts, 2*I, H] / [local_experts, H, I],
    with FP32 per-output-channel scales [local_experts, 2*I] / [local_experts, H].
    Prepare raw [gate...][up...] L1 rows once with
    transform_weights_for_mega_moe; compute consumes its interleaved pairs.
    GEMM1 accumulates INT32 and dequantizes to FP32. Gate/up inputs and
    activation arithmetic remain FP32. The final activation is rounded once
    to BF16 scratch, then converted to FP32 for whole-row INT8 quantization.
    INT8 quantization rounds to the nearest integer with ties to even.
    GEMM2 keeps its BF16 scatter and weighted combine semantics.
    Supports swiglu, swiglu_step, situ and swiglu_oai using FP4's activation formulas.
    Both modes use native PPU sigmoid/tanh instructions. For SiTU divisions,
    fast_math=True uses reciprocal multiplication; False uses regular FP32 division.
    STEP clamps after SiLU; SwiGLU/OAI clamp the gate.
    SiTU defaults to situ_beta=4.0 and situ_linear_beta=25.0; explicitly pass
    situ_linear_beta=None to disable the up softcap. Both betas must otherwise
    be positive and finite, with no clamp/alpha. OAI's positive finite activation_alpha
    defaults to 1.702. The source backend's quantization-mode option is not exposed.
    Split-copy overlaps the independent copy grid with GEMM1; whole-row
    quantization follows GEMM1.
    Prepare the workspace and warm up kernels before Graph capture.
    recipe must be (1, 1, 0): one scale per token/output channel, with 0
    denoting the full K dimension of each GEMM (H for L1, I for L2).
    y is contiguous BF16 [C,H], T <= C <= token capacity; unused rows produce
    zeros. Retain inputs, weights, output and buffer until asynchronous execution
    and captured Graphs retire. The expected-M estimate is internal.
    cumulative_local_expert_recv_stats is an optional
    contiguous CUDA int32 vector of local-expert counts, incremented once per
    valid route on every call, including routes with zero weight. Initialize
    or reset the cumulative counters in the caller.
    """
    if (not isinstance(sym_buffer, SymmBuffer) or sym_buffer.mma_type != 'int8xint8'
            or sym_buffer.buffer is None):
        raise ValueError("int8_int8_mega_moe requires a live SymmBuffer(mma_type='int8xint8')")
    activation = _normalize_activation(activation)
    # C++ infers dimensions from weights; reject a differently shaped buffer before entering it.
    groups = sym_buffer.num_experts // sym_buffer.group.size()
    for pair, shape in ((l1_weights, (groups, 2 * sym_buffer.intermediate_hidden, sym_buffer.hidden)),
                        (l2_weights, (groups, sym_buffer.hidden, sym_buffer.intermediate_hidden))):
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or not isinstance(pair[0], torch.Tensor) or tuple(pair[0].shape) != shape):
            raise ValueError("weight shape must match the INT8 MegaMoE buffer")
    if activation != 'situ':
        situ_beta = None if situ_beta == 4.0 else situ_beta
        situ_linear_beta = None if situ_linear_beta == 25.0 else situ_linear_beta
    _C.int8_int8_mega_moe(
        y, l1_weights, l2_weights, cumulative_local_expert_recv_stats, sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank, sym_buffer.num_experts, sym_buffer.num_topk,
        tuple(recipe), activation, activation_clamp, fast_math,
        situ_beta, situ_linear_beta, activation_alpha,
        sym_buffer.staging_config)


def _interleave_weights(tensor: torch.Tensor, gran: int = 8) -> torch.Tensor:
    experts, n, k = tensor.shape
    return (tensor.reshape(experts, 2, n // (2 * gran), gran, k)
            .transpose(1, 2).contiguous().reshape(experts, n, k))


def _check_routed_weights(l1_weights, l2_weights, dtype, blockwise=False):
    for name, pair in (("l1_weights", l1_weights), ("l2_weights", l2_weights)):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError(f"{name} must be a (weight, scale) pair")
        if any(not isinstance(t, torch.Tensor) for t in pair):
            raise TypeError(f"{name} weights and scales must be tensors")
        if any(t.ndim != 3 for t in pair):
            raise ValueError(f"{name} must contain rank-3 weights and scales")
        w, s = pair
        if (
            w.dtype != dtype
            or s.dtype != (torch.uint8 if dtype == torch.uint8 else torch.float32)
            or not w.is_cuda
            or not s.is_cuda
            or not w.is_contiguous()
            or not s.is_contiguous()
            or w.device != s.device
        ):
            raise ValueError(f"invalid {name} dtype, device or layout")
        e, n, packed_k = w.shape
        k = packed_k * (2 if dtype == torch.uint8 else 1)
        expected = (e, n // 128, k // 128) if blockwise else (e, n, k // 32 if dtype == torch.uint8 else 1)
        if s.shape != expected:
            raise ValueError(f"invalid {name} scale shape: expected {expected}")
    e, n, packed_h = l1_weights[0].shape
    i, h = n // 2, l2_weights[0].shape[1]
    if (
        e <= 0
        or h <= 0
        or h % 256
        or i <= 0
        or i % 128
        or n != 2 * i
        or packed_h != h // (2 if dtype == torch.uint8 else 1)
        or l2_weights[0].shape != (e, h, i // (2 if dtype == torch.uint8 else 1))
        or l1_weights[0].device != l2_weights[0].device
    ):
        raise ValueError("weights must represent matching [E,2I,H] and [E,H,I] expert matrices")
    return e, h, i


def transform_weights_for_fp8_mega_moe(
        l1_weights: Tuple[torch.Tensor, torch.Tensor], l2_weights: Tuple[torch.Tensor, torch.Tensor],
        quantization: str = "channelwise",
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Reorder gate/up rows without requantizing E4M3 weights or FP32 scales."""
    if quantization not in ("channelwise", "blockwise"):
        raise ValueError("FP8 quantization must be 'channelwise' or 'blockwise'")
    blockwise = quantization == "blockwise"
    e, h, i = _check_routed_weights(l1_weights, l2_weights, torch.float8_e4m3fn, blockwise)
    w, s = l1_weights
    if blockwise:
        w = _interleave_weights(w.view(torch.uint8), 128).view(w.dtype)
        s = s.reshape(e, 2, i // 128, h // 128).transpose(1, 2).contiguous().reshape_as(s)
    else:
        w = _interleave_weights(w.view(torch.uint8)).view(w.dtype)
        s = _interleave_weights(s)
    return (w, s), l2_weights


def transform_weights_for_w4a16_mega_moe(
        l1_weights: Tuple[torch.Tensor, torch.Tensor], l2_weights: Tuple[torch.Tensor, torch.Tensor],
        activation: str = "situ",
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Pack canonical MXFP4 weights and UE8M0 scales for BF16 x MXFP4."""
    _normalize_activation(activation)
    _check_routed_weights(l1_weights, l2_weights, torch.uint8)

    def pack_scales(scales):
        e, n, groups = scales.shape
        return (
            scales.reshape(e, n // 64, 8, 8, groups // 2, 2)
            .permute(0, 1, 4, 3, 2, 5)
            .contiguous()
            .reshape(e, n // 64, groups // 2 * 128)
        )

    w1, s1 = l1_weights
    w2, s2 = l2_weights
    return (_interleave_weights(w1), pack_scales(_interleave_weights(s1))), (w2, pack_scales(s2))


def _check_routed_buffer(
    y: torch.Tensor,
    l1_weights: Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, float]],
    sym_buffer: SymmBuffer,
    weight_components: int = 2,
) -> None:
    sym_buffer._check_live()
    if (
        not isinstance(y, torch.Tensor)
        or y.ndim != 2
        or y.shape[1] != sym_buffer.hidden
    ):
        raise ValueError("output must have shape [tokens, workspace hidden]")
    if (not isinstance(l1_weights, (tuple, list)) or len(l1_weights) != weight_components
            or not isinstance(l1_weights[0], torch.Tensor)
            or l1_weights[0].ndim != 3 or l1_weights[0].shape[1] != 2 * sym_buffer.intermediate_hidden):
        raise ValueError("l1_weights must match the workspace intermediate_hidden")


def fp8_fp8_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: SymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    *,
    l1_weights_replicas: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    l2_weights_replicas: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    activation_alpha: Optional[float] = None,
    situ_beta: Optional[float] = 4.0,
    situ_linear_beta: Optional[float] = 25.0,
) -> None:
    """Complete FP8 MoE; scales follow sym_buffer.quantization, output is BF16.

    Original routing weights are applied exactly once in combine. The C++
    implementation runs dispatch, GEMM1/activation/quantization, GEMM2/scatter,
    and completion. Master and replica tensors may be separate allocations.
    activation_alpha follows fp4_fp4_mega_moe: OAI-only, with None using 1.702.
    All four activations are supported; SiTU softcap parameters follow
    fp4_fp4_mega_moe, including situ_linear_beta=None for uncapped up values.
    """
    if not isinstance(sym_buffer, SymmBuffer) or sym_buffer.mma_type != 'fp8xfp8':
        raise TypeError("fp8_fp8_mega_moe requires SymmBuffer(mma_type='fp8xfp8')")
    _check_routed_buffer(y, l1_weights, sym_buffer)
    activation = _normalize_activation(activation)
    if activation != 'situ':
        situ_beta = None if situ_beta == 4.0 else situ_beta
        situ_linear_beta = None if situ_linear_beta == 25.0 else situ_linear_beta
    _C.fp8_fp8_mega_moe(
        y, l1_weights, l2_weights, cumulative_local_expert_recv_stats,
        sym_buffer.buffer, sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank, sym_buffer.num_experts, sym_buffer.num_topk,
        activation, activation_clamp, fast_math, activation_alpha,
        l1_weights_replicas, l2_weights_replicas, sym_buffer.quantization,
        situ_beta, situ_linear_beta, sym_buffer.staging_config,
    )


def bf16_fp4_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: SymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    activation: str = "situ",
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    *,
    l1_weights_replicas: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    l2_weights_replicas: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    situ_beta: Optional[float] = 4.0,
    situ_linear_beta: Optional[float] = 25.0,
    activation_alpha: Optional[float] = None,
) -> None:
    """Complete BF16 x MXFP4 MoE with BF16 output in original token order.

    SiTU parameters follow fp4_fp4_mega_moe; situ_linear_beta=None disables
    the up-branch softcap. situ_beta must be positive and finite.
    SwiGLU, STEP and OAI are also supported, with OAI-only activation_alpha.
    """
    if not isinstance(sym_buffer, SymmBuffer) or sym_buffer.mma_type != 'bf16xfp4':
        raise TypeError("bf16_fp4_mega_moe requires SymmBuffer(mma_type='bf16xfp4')")
    _check_routed_buffer(y, l1_weights, sym_buffer)
    activation = _normalize_activation(activation)
    if activation != 'situ':
        situ_beta = None if situ_beta == 4.0 else situ_beta
        situ_linear_beta = None if situ_linear_beta == 25.0 else situ_linear_beta
    _C.bf16_fp4_mega_moe(
        y, l1_weights, l2_weights, cumulative_local_expert_recv_stats,
        sym_buffer.buffer, sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank, sym_buffer.num_experts, sym_buffer.num_topk,
        activation, activation_clamp, fast_math, situ_beta, situ_linear_beta,
        l1_weights_replicas, l2_weights_replicas, activation_alpha, sym_buffer.staging_config,
    )


def transform_weights_for_w4a8_mega_moe(
    l1_weights: Tuple[torch.Tensor, torch.Tensor], l2_weights: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, float], Tuple[torch.Tensor, torch.Tensor, float]]:
    """Pack MXFP4 weights and UE8M0 scales, returning each bank's inverse scale.

    The inverse scale compensates weight exponent rebasing; it is independent
    of row activation scales and routing weights. Replica banks can be prepared
    separately and may have different inverse scales.
    """
    _check_routed_weights(l1_weights, l2_weights, torch.uint8)
    w1, s1 = l1_weights
    first = _C.preprocess_weights_and_scales(
        _C.PreprocessMode.W4A8_MXFP4_MMA, False,
        _interleave_weights(w1), _interleave_weights(s1))
    second = _C.preprocess_weights_and_scales(
        _C.PreprocessMode.W4A8_MXFP4_MMA, False, *l2_weights)
    return first, second


def fp8_fp4_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor, float],
    l2_weights: Tuple[torch.Tensor, torch.Tensor, float],
    sym_buffer: SymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    *,
    l1_weights_replicas: Optional[Tuple[torch.Tensor, torch.Tensor, float]] = None,
    l2_weights_replicas: Optional[Tuple[torch.Tensor, torch.Tensor, float]] = None,
    situ_beta: Optional[float] = 4.0,
    situ_linear_beta: Optional[float] = 25.0,
    activation_alpha: Optional[float] = None,
) -> None:
    """Complete E4M3 x MXFP4 MoE, applying routing weights once in combine.

    SiTU and OAI parameters follow fp4_fp4_mega_moe. situ_linear_beta=None
    disables the up softcap; activation_alpha applies only to OAI.
    """
    if not isinstance(sym_buffer, SymmBuffer) or sym_buffer.mma_type != 'fp8xfp4':
        raise TypeError("fp8_fp4_mega_moe requires SymmBuffer(mma_type='fp8xfp4')")
    _check_routed_buffer(y, l1_weights, sym_buffer, weight_components=3)
    activation = _normalize_activation(activation)
    if activation != 'situ':
        situ_beta = None if situ_beta == 4.0 else situ_beta
        situ_linear_beta = None if situ_linear_beta == 25.0 else situ_linear_beta
    _C.fp8_fp4_mega_moe(
        y, l1_weights, l2_weights, cumulative_local_expert_recv_stats,
        sym_buffer.buffer, sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank, sym_buffer.num_experts, sym_buffer.num_topk,
        activation, activation_clamp, fast_math, situ_beta, situ_linear_beta, activation_alpha,
        l1_weights_replicas, l2_weights_replicas, sym_buffer.staging_config)
