import torch
from typing import Tuple


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def ceil_to_ue8m0(x: torch.Tensor):
    bits = x.abs().float().view(torch.int)
    exp = ((bits >> 23) & 0xFF) + (bits & 0x7FFFFF).bool().int()
    return (exp.clamp(1, 254) << 23).view(torch.float)


def pack_ue8m0_to_int(x: torch.Tensor):
    assert x.dtype == torch.float and x.size(-1) % 4 == 0
    x_int = x.view(torch.int)
    assert (x_int >= 0).all() and (x_int & 0x7fffff == 0).all()
    return (x_int >> 23).to(torch.uint8).view(torch.int)


def per_token_cast_to_fp8(x: torch.Tensor, use_ue8m0: bool = False, gran_k: int = 128,
                          use_packed_ue8m0: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    assert not use_packed_ue8m0 or use_ue8m0
    m, n = x.shape
    padded_n = align(n, gran_k)
    x_padded = torch.empty((m, padded_n), dtype=x.dtype, device=x.device).fill_(0)
    x_padded[:, :n] = x
    x_view = x_padded.view(m, padded_n // gran_k, gran_k)
    x_amax = x_view.abs().float().amax(dim=2).view(m, padded_n // gran_k).clamp(1e-4)
    sf = x_amax / 448.0
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_fp8 = (x_view * (1.0 / sf.unsqueeze(2))).to(torch.float8_e4m3fn).view(m, padded_n)[:, :n].contiguous()
    if use_packed_ue8m0:
        # `pack_ue8m0_to_int` packs 4 ue8m0 bytes into one int32, so the scale count
        # must be a multiple of 4. Small head dims (e.g. 32 with gran_k=32 -> 1 scale)
        # pad with 1.0 (= 2^0, mantissa-zero so it satisfies the pack assert); the
        # padding scales cover no real elements and are never read by the kernel.
        num_sf = sf.size(-1)
        if num_sf % 4 != 0:
            pad = align(num_sf, 4) - num_sf
            sf = torch.nn.functional.pad(sf, (0, pad), value=1.0)
        return x_fp8, pack_ue8m0_to_int(sf)
    return x_fp8, sf


def per_channel_cast_to_fp8(x: torch.Tensor, use_ue8m0: bool = False, gran_k: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 and x.size(0) % gran_k == 0
    m, n = x.shape
    x_view = x.view(-1, gran_k, n)
    x_amax = x_view.abs().float().amax(dim=1).view(-1, n).clamp(1e-4)
    sf = x_amax / 448.0
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    return (x_view * (1.0 / sf.unsqueeze(1))).to(torch.float8_e4m3fn).view(m, n), sf


def per_block_cast_to_fp8(x: torch.Tensor, use_ue8m0: bool = False, gran_k: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    x_padded = torch.zeros((align(m, gran_k), align(n, gran_k)), dtype=x.dtype, device=x.device)
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, gran_k, x_padded.size(1) // gran_k, gran_k)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x_view * (1.0 / sf)).to(torch.float8_e4m3fn)
    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), sf.view(x_view.size(0), x_view.size(2))


def per_custom_dims_cast_to_fp8(x: torch.Tensor, dims: Tuple, use_ue8m0: bool = False, keep_scale_dim: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    excluded_dims = tuple([i for i in range(x.dim()) if i not in set(dims)])
    x_amax = x.abs().float().amax(dim=excluded_dims, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)
    if keep_scale_dim:
        return x_scaled, sf
    return x_scaled, sf.squeeze()


def per_token_cast_to_int8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape

    x_view = x.view(m, -1, n)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)

    scale = 127.0 / x_amax.unsqueeze(2)
    x_normalized = x_view * scale
    x_int8 = x_normalized.round().clamp(-128, 127).to(torch.int8)
    x_int8 = x_int8.view(m, -1)
    return x_int8, (x_amax / 127.0).view(m, -1)


def _quantize_to_fp4_e2m1(x: torch.Tensor) -> torch.Tensor:
    ax = x.abs()
    # {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    # midpoints: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    code = torch.zeros_like(x, dtype=torch.uint8)
    for boundary in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        code += (ax > boundary).to(torch.uint8)
    sign = (x < 0) & (code != 0)
    code = code | (sign.to(torch.uint8) << 3)
    return code.view(torch.int8)


class _FP4WithScaleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gran_k):
        from .. import _C
        result = _C._try_per_token_cast_to_fp4(x, gran_k, False, False)
        if result is not None:
            ctx.save_for_backward(x)
            ctx.gran_k = gran_k
            # The integer codes have no derivative. Avoid a full-size zero gradient.
            ctx.set_materialize_grads(False)
        return result

    @staticmethod
    def backward(ctx, _grad_codes, grad_scale):
        from .. import _C
        x, = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        if not create_graph:
            grad_x = _C._try_token_fp4_scale_backward(x, grad_scale, ctx.gran_k)
            if grad_x is not None:
                return grad_x, None

        # Higher-order gradients need a differentiable scale computation.
        with torch.enable_grad():
            # Stop the inner grad at a view so hooks on x run only once.
            source = x.view_as(x)
            _, sf = _fp4_groups_and_scales(source, ctx.gran_k)
            grad_x, = torch.autograd.grad(sf, source, grad_scale, create_graph=create_graph)
        return grad_x, None


def per_token_cast_to_fp4(x: torch.Tensor, use_ue8m0: bool, gran_k: int = 128,
                          use_packed_ue8m0: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows to E2M1 with the even column in the low nibble.

    M890 supports fused casts of strided BF16, FP16 and FP32 inputs with
    groups of 32 or 128 and even widths. Other inputs use eager operations.
    """
    _, n = x.shape
    assert n % 2 == 0
    assert not use_packed_ue8m0 or use_ue8m0
    # The raw-pointer kernel supports ordinary reverse-mode autograd.
    if (x.is_cuda and gran_k in (32, 128) and not torch._C._are_functorch_transforms_active()
            and (use_ue8m0 or torch.autograd.forward_ad.unpack_dual(x).tangent is None)):
        from .. import _C
        if not use_ue8m0 and x.requires_grad and torch.is_grad_enabled():
            result = _FP4WithScaleGrad.apply(x, gran_k)
        else:
            result = _C._try_per_token_cast_to_fp4(x, gran_k, use_ue8m0, use_packed_ue8m0)
        if result is not None:
            return result
    return _per_token_cast_to_fp4_ref(x, use_ue8m0, gran_k, use_packed_ue8m0)


def _fp4_groups_and_scales(x, gran_k):
    m, n = x.shape
    padded_n = align(n, gran_k)
    x_padded = torch.zeros((m, padded_n), dtype=x.dtype, device=x.device)
    x_padded[:, :n] = x
    x_view = x_padded.view(m, -1, gran_k)
    x_amax = x_view.abs().float().amax(dim=2).clamp_min(1e-4)
    return x_view, x_amax / 6.0


def _per_token_cast_to_fp4_ref(x, use_ue8m0, gran_k, use_packed_ue8m0):
    m, n = x.shape
    x_view, sf = _fp4_groups_and_scales(x, gran_k)
    padded_n = x_view.size(1) * gran_k
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = x_view * (1.0 / sf.unsqueeze(2))
    codes = _quantize_to_fp4_e2m1(x_scaled).view(m, padded_n)  # int8, (m, padded_n)
    codes2 = codes.view(m, padded_n // 2, 2)
    packed = (codes2[:, :, 0] & 0x0F) | ((codes2[:, :, 1] & 0x0F) << 4)  # int8
    if use_packed_ue8m0:
        # `pack_ue8m0_to_int` packs 4 ue8m0 bytes into one int32, so the scale count
        # must be a multiple of 4. Small head dims (e.g. 64 with gran_k=32 -> 2 scales)
        # pad with 1.0 (= 2^0, mantissa-zero so it satisfies the pack assert); the
        # padding scales cover no real elements and are never read by the kernel.
        num_sf = sf.size(-1)
        if num_sf % 4 != 0:
            pad = align(num_sf, 4) - num_sf
            sf = torch.nn.functional.pad(sf, (0, pad), value=1.0)
        return packed[:, :n // 2].contiguous(), pack_ue8m0_to_int(sf)
    return packed[:, :n // 2].contiguous(), sf


def transpose_packed_fp4(a: torch.Tensor) -> torch.Tensor:
    assert a.dtype == torch.int8
    assert a.dim() == 2
    m, n2 = a.shape
    n = n2 * 2
    assert (m % 2) == 0
    lo = a & 0x0F
    hi = (a >> 4) & 0x0F
    codes = torch.empty((m, n), device=a.device, dtype=torch.int8)
    codes[:, 0::2], codes[:, 1::2] = lo, hi
    codes_t = codes.transpose(0, 1).contiguous()
    codes2 = codes_t.view(n, m // 2, 2)
    out = (codes2[:, :, 0] & 0x0F) | ((codes2[:, :, 1] & 0x0F) << 4)
    return out.contiguous()


def _dequantize_from_fp4_e2m1(x: torch.Tensor) -> torch.Tensor:
    fp4_values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=torch.float)
    sign, value_idx = (x & 0x08) != 0, (x & 0x07).to(torch.int)
    value = fp4_values[value_idx]
    return torch.where(sign & (value_idx != 0), -value, value)


def unpack_ue8m0_from_int(packed_sf: torch.Tensor) -> torch.Tensor:
    return (packed_sf.view(torch.uint8).to(torch.int) << 23).view(torch.float)


def cast_back_from_fp4(packed: torch.Tensor, sf: torch.Tensor, gran_k: int = 128,
                       use_packed_ue8m0: bool = False) -> torch.Tensor:
    m, n2 = packed.shape
    n = n2 * 2
    if use_packed_ue8m0:
        sf = unpack_ue8m0_from_int(sf)
    unpacked = torch.zeros((m, n), dtype=torch.int8, device=packed.device)
    unpacked[:, ::2] = packed & 0x0F
    unpacked[:, 1::2] = (packed >> 4) & 0x0F
    x_dequantized = _dequantize_from_fp4_e2m1(unpacked)
    group_idx = torch.arange(n, device=packed.device) // gran_k
    x_restored = x_dequantized * sf[:, group_idx]
    return x_restored


def cast_back_from_fp8(x_fp8: torch.Tensor, sf: torch.Tensor, gran_k: int = 128,
                       use_packed_ue8m0: bool = False) -> torch.Tensor:
    m, n = x_fp8.shape
    if use_packed_ue8m0:
        sf = unpack_ue8m0_from_int(sf)
    group_idx = torch.arange(n, device=x_fp8.device) // gran_k
    return x_fp8.float() * sf[:, group_idx]
