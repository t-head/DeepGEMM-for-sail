"""Gated activations and quantization, including PPU1.5 scale layout."""
from functools import partial
import torch
import torch.nn.functional as F
import deep_gemm
from deep_gemm.testing.numeric import calc_diff


def activation_api(activation_mode, quant_mode, input, *, masked_m=None, **kwargs):
    """Exercise dense and masked entry points with the same numerical cases."""
    if masked_m is not None:
        return deep_gemm.activation_and_mul_masked(activation_mode, quant_mode, input, masked_m, **kwargs)
    return deep_gemm.activation_and_mul(activation_mode, quant_mode, input, **kwargs)


def activation_reference(x, limit=0.):
    gate, up = x.float().chunk(2, dim=-1)
    if limit > 0:
        limit = torch.tensor(limit, dtype=torch.bfloat16).float().item()
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit)
    return F.silu(gate) * up


def check(actual, expected, name):
    assert torch.isfinite(actual).all(), name
    diff = calc_diff(actual, expected).item()
    assert diff < .0015, f'{name}: {diff=}'
    print(f'PASS {name}: diff={diff:.8g}')


def test_fp8_channel_activation():
    from quantization import quant_activation
    for n, limit in ((17, 0.), (128, 0.), (384, 2.)):
        x = (torch.randn(2, 3, 2*n, device='cuda') * 4).bfloat16()
        x[0, 0].zero_()
        expected_q, expected_s = quant_activation(activation_reference(x, limit))
        aq, scale = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.FP8_CHANNEL, x, swiglu_limit=limit)
        assert aq.shape == (2, 3, n) and scale.shape == (2, 3, 1)
        assert aq.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
        torch.testing.assert_close(scale, expected_s, rtol=2e-6, atol=1e-12)
        check(aq.float()*scale, expected_q.float()*expected_s, f'activation N={n} limit={limit}')
        folded_q, folded_s = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.FP8_CHANNEL, x, swiglu_limit=limit, weight_inv_scale=0.03125)
        assert torch.equal(aq.view(torch.uint8), folded_q.view(torch.uint8))
        torch.testing.assert_close(folded_s, scale * .03125, rtol=0, atol=0)
    aq, scale = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.FP8_CHANNEL, torch.empty(0, 256, device='cuda', dtype=torch.bfloat16))
    assert aq.shape == (0, 128) and scale.shape == (0, 1)


def test_bf16_activation():
    for n, limit in ((17, 0.), (128, 0.), (384, 2.)):
        x = (torch.randn(2, 3, 2*n, device='cuda') * 4).bfloat16()
        x[0, 0].zero_()
        actual = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.BF16, x, swiglu_limit=limit)
        assert actual.shape == (2, 3, n) and actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual, activation_reference(x, limit).bfloat16(), rtol=.008, atol=1e-6)
        check(actual, activation_reference(x, limit).bfloat16(), f'BF16 activation N={n} limit={limit}')
    actual = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.BF16, torch.empty(0, 256, device='cuda', dtype=torch.bfloat16))
    assert actual.shape == (0, 128)


def reference(input, fp4, limit, value=None):
    if value is None:
        gate, up = input.float().chunk(2, -1)
        if limit > 0:
            limit = torch.tensor(limit, dtype=torch.bfloat16).float().item()
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
        value = F.silu(gate) * up
    n = value.shape[-1]
    padded = F.pad(value, (0, (-n) % 32)).reshape(*value.shape[:-1], -1, 32)
    maximum = padded.abs().amax(-1).clamp_min(1e-10 if fp4 else 1e-30)
    scale = maximum * (1 / (6 if fp4 else 448))
    bits = scale.contiguous().view(torch.int32)
    if fp4:
        exponent = (((bits + 0x7fffff) & 0x7f800000) >> 23).byte()
    else:
        exponent = ((bits >> 23) + ((bits & 0x7fffff) != 0).int()).clamp(1, 254).byte()
    scale = torch.exp2(exponent.float() - 127)
    normalized = padded / scale[..., None]
    if fp4:
        magnitude = normalized.abs()
        codes = torch.zeros_like(normalized, dtype=torch.uint8)
        for i, boundary in enumerate((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)):
            codes += ((magnitude > boundary) | ((magnitude == boundary) & bool(i % 2))).byte()
        codes |= torch.signbit(normalized).byte() << 3
        codes = codes.flatten(-2)[..., :n]
        output = codes[..., ::2] | (codes[..., 1::2] << 4)
    else:
        output = normalized.flatten(-2)[..., :n].clamp(-448, 448).to(torch.float8_e4m3fn)
    return output, exponent


def decode(data, scales, fp4):
    if fp4:
        codes = torch.stack((data & 15, data >> 4), -1).flatten(-2).long()
        table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device=data.device)
        values = table[codes]
    else:
        values = data.float()
    return values * torch.exp2(scales.float()-127).repeat_interleave(32, -1)[..., :values.shape[-1]]


def test_mx_activation():
    for n in (2, 32, 48, 64, 96, 384, 1024):
        for batched in (False, True):
            shape = (2, 17, 2*n) if batched else (17, 2*n)
            input = (torch.randn(shape, device='cuda') * 4).bfloat16()
            input.reshape(-1, 2*n)[0].zero_()
            for limit in (0., 2.1):
                for fp4 in (True, False):
                    if fp4:
                        data, scales = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, input, swiglu_limit=limit, reorder_scale=False)
                    else:
                        data, scales = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP8, input, swiglu_limit=limit)
                    ref_data, ref_scales = reference(input, fp4, limit)
                    assert data.shape == (*shape[:-1], n//2 if fp4 else n)
                    assert data.dtype == (torch.uint8 if fp4 else torch.float8_e4m3fn)
                    assert scales.dtype == torch.uint8 and scales.is_contiguous()
                    assert torch.equal(scales, ref_scales), f'scale mismatch {n=} {limit=} {fp4=}'
                    actual, expected = decode(data, scales, fp4), decode(ref_data, ref_scales, fp4)
                    diff = calc_diff(actual, expected).item()
                    assert torch.isfinite(actual).all() and diff < .0015, (n, limit, fp4, diff)
                    if fp4:
                        packed, reordered = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, input, swiglu_limit=limit)
                        assert torch.equal(packed, data)
                        _, layout_ref = deep_gemm.preprocess_weights_and_scales(
                            deep_gemm.PreprocessMode.MXFP4, False, weight_scale=scales)
                        assert reordered.shape == layout_ref.shape
                        assert all(size <= 1 or actual == expected for size, actual, expected in
                                   zip(reordered.shape, reordered.stride(), layout_ref.stride()))
                        assert torch.equal(reordered, layout_ref), f'scale layout mismatch {n=}'
                    print(f'PASS MX activation {n=} {batched=} {limit=} {fp4=}: diff={diff:.8g}')
    for shape in ((0, 256), (2, 0, 96), (0, 17, 64)):
        input = torch.empty(shape, device='cuda', dtype=torch.bfloat16)
        for api in (partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4), partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP8)):
            data, scales = api(input)
            assert data.numel() == scales.numel() == 0
    print('PASS MX activation empty tensors')

    # Odd MXFP8 row strides require byte stores and a single-element final pair.
    input = torch.randn(2, 7, 34, device='cuda', dtype=torch.bfloat16)
    data, scales = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP8, input)
    ref_data, ref_scales = reference(input, False, 0.)
    assert torch.equal(scales, ref_scales)
    assert torch.equal(data.view(torch.uint8), ref_data.view(torch.uint8))
    print('PASS MXFP8 odd N pair-store fallback')
    # Positive limits rounding to BF16 zero must still apply clipping.
    input = torch.randn(3, 64, device='cuda', dtype=torch.bfloat16)
    packed, scales = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, input, swiglu_limit=1e-42, reorder_scale=False)
    assert ((packed & 0x77) == 0).all()
    assert torch.equal(scales, reference(input, True, 1e-42)[1])
    print('PASS MXFP4 positive limit rounding to BF16 zero')


def test_per_token_cast_to_fp4():
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        _check_per_token_cast_to_fp4(dtype)


def _check_per_token_cast_to_fp4(dtype):
    from unittest.mock import patch
    from deep_gemm.utils import math
    from deep_gemm.utils.math import _per_token_cast_to_fp4_ref

    # Scale 1.0 keeps all seven midpoints exact. Include both signs, zeros,
    # a partial last group, and padding across a block boundary.
    device = torch.accelerator.current_accelerator()
    ties = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.], dtype=dtype)
    limits = torch.full_like(ties, float('inf'))
    neighbors = torch.cat((ties, torch.nextafter(ties, limits), torch.nextafter(ties, -limits)))
    x = torch.randn((5, 520), device=device, dtype=dtype)
    x[0].zero_()
    x[1].zero_()
    for start, sign in [(0, 1), (32, -1)]:
        x[1, start:start + neighbors.numel()] = sign * neighbors
        x[1, start + 31] = 6.
    x[2, :4] = torch.tensor([float('nan'), float('inf'), -float('inf'), -0.0])
    x[3, :4] = torch.tensor([-0.125, 6.0, -6.0, 0.125])
    # Both shapes span whole blocks. At width 128 the packed group-128
    # scale still needs three bytes of padding on every row.
    dense = x[:, :512].contiguous()
    short = x[:4, :128].contiguous()
    for gran_k in (32, 128):
        for ue8m0, packed in [(False, False), (True, False), (True, True)]:
            for t in (dense, short, x, x[:, :66], torch._neg_view(dense)):
                values, scales = deep_gemm.per_token_cast_to_fp4(t, ue8m0, gran_k, packed)
                ref, sf = _per_token_cast_to_fp4_ref(t, ue8m0, gran_k, packed)
                torch.testing.assert_close(values, ref, rtol=0, atol=0)
                torch.testing.assert_close(scales, sf, rtol=0, atol=0, equal_nan=True)
                assert values.is_contiguous() and scales.is_contiguous()
                if packed:
                    groups = (t.size(1) + gran_k - 1) // gran_k
                    assert (scales.view(torch.uint8)[:, groups:] == 127).all()

    # Vary the base alignment independently of the row stride. A packed
    # row can end in one, two or three bytes, even with aligned input.
    if torch.get_device_module(device).get_device_capability() == (8, 9) and not deep_gemm.get_compile_mode():
        layouts = (x[:, :514], x[:, 4:520], x[:, 2:520], x[:, 1:513],
                   x[:, :66].contiguous(), x[:, :519].contiguous()[:, :512],
                   x[:, :132:2], x[:4].T, x[:1, :66].expand(5, -1),
                   x[:, :1].expand(-1, 66), torch._neg_view(x[:, 1:67]))
        for view in layouts:
            t = view.detach().requires_grad_()
            expected = _per_token_cast_to_fp4_ref(t, True, 32, True)
            _, sf = _per_token_cast_to_fp4_ref(t, False, 32, False)
            grad = torch.randn_like(sf)
            ref_dx, = torch.autograd.grad(sf, t, grad)
            # An eager fallback would otherwise pass all numerical checks.
            with patch.object(math, '_fp4_groups_and_scales', side_effect=AssertionError('unexpected fallback')):
                actual = deep_gemm.per_token_cast_to_fp4(t, True, 32, True)
                _, scale = deep_gemm.per_token_cast_to_fp4(t, False, 32)
                dx, = torch.autograd.grad(scale, t, grad)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0, equal_nan=True)

    # Cross-thread ties, clamp_min on both sides, NaNs and partial groups.
    x[0, :32] = 1e-5
    x[0, 32:64] = 1e-4
    x[3, 17] = -6.
    x[4, -8:] = -2.
    for gran_k in (32, 128):
        for t in (x[:, :512].contiguous(), x, x[:, :66]):
            t = t.detach().requires_grad_()
            codes, scales = deep_gemm.per_token_cast_to_fp4(t, False, gran_k)
            ref, sf = _per_token_cast_to_fp4_ref(t, False, gran_k, False)
            assert not codes.requires_grad and scales.requires_grad
            torch.testing.assert_close(codes, ref, rtol=0, atol=0)
            torch.testing.assert_close(scales, sf, rtol=0, atol=0, equal_nan=True)
            # Cover both zero-stride gradients from sum and arbitrary upstream weights.
            for grad in (torch.ones((), device=device).expand_as(sf), torch.randn_like(sf.T).T):
                dx, = torch.autograd.grad(scales, t, grad, retain_graph=True)
                expected, = torch.autograd.grad(sf, t, grad, retain_graph=True)
                torch.testing.assert_close(dx, expected, rtol=0, atol=0, equal_nan=True)

    # Higher-order derivatives must retain the dependence on the incoming gradient.
    t = torch.randn((4, 128), device=device, dtype=dtype, requires_grad=True)

    def second_derivative(sf):
        grad, = torch.autograd.grad(sf.square().sum(), t, create_graph=True)
        return torch.autograd.grad(grad.sum(), t)[0]

    _, scales = deep_gemm.per_token_cast_to_fp4(t, False)
    _, sf = _per_token_cast_to_fp4_ref(t, False, 128, False)
    torch.testing.assert_close(second_derivative(scales), second_derivative(sf), rtol=0, atol=0)


def test_fp4_gemm_consumption():
    # Both scale layouts must be directly accepted by the PPU1.5 FP4 GEMM API.
    from deep_gemm.utils.math import per_token_cast_to_fp4, cast_back_from_fp4
    input = torch.randn(17, 256, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(64, 128, device='cuda', dtype=torch.bfloat16)
    packed, scale = per_token_cast_to_fp4(weight, use_ue8m0=True, gran_k=32)
    raw_scale = ((scale.float().view(torch.int32) >> 23) & 255).byte()
    rhs = deep_gemm.preprocess_weights_and_scales(
        deep_gemm.PreprocessMode.MXFP4, False, packed.view(torch.uint8), raw_scale)
    ref_weight = cast_back_from_fp4(packed, scale, gran_k=32).float()
    outputs = []
    for reorder in (False, True):
        lhs = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, input, reorder_scale=reorder)
        out = torch.empty(17, 64, device='cuda', dtype=torch.bfloat16)
        deep_gemm.gemm_fp4_fp4_bf16_nt(lhs, rhs, None, out)
        raw = reference(input, True, 0.)[1]
        expected = (decode(lhs[0], raw, True) @ ref_weight.T).bfloat16()
        diff = calc_diff(out, expected).item()
        assert diff < .0015, diff
        outputs.append(out)
        print(f'PASS FP4 GEMM consumption {reorder=}: diff={diff:.8g}')
    assert torch.equal(*outputs)


def test_masked_activation():
    counts = torch.tensor([0, 1, 7, 17], device='cuda', dtype=torch.int32)
    for n in (2, 48, 128, 384, 1024):
        x = (torch.randn(4, 17, 2*n, device='cuda') * 4).bfloat16()
        x[2, 0].zero_()
        for limit in (None, 2.1):
            variants = (
                (partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.BF16),
                 partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.BF16), {}),
                (partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.FP8_CHANNEL),
                 partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.FP8_CHANNEL), {'weight_inv_scale': .03125}),
                (partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4),
                 partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4), {'reorder_scale': False}),
                (partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4),
                 partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4), {}),
                (partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP8),
                 partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP8), {}),
            )
            for dense, masked, kwargs in variants:
                expected = dense(x, swiglu_limit=limit, **kwargs)
                # Hint much smaller than valid counts: loops must still cover all rows.
                actual = masked(x, masked_m=counts, swiglu_limit=limit, expected_m=1, **kwargs)
                actual = actual if isinstance(actual, tuple) else (actual,)
                expected = expected if isinstance(expected, tuple) else (expected,)
                if len(actual) == 2 and actual[1].dtype == torch.uint16:
                    assert actual[1].shape == (4, 17, (n+63)//64)
                for e, valid in enumerate((0, 1, 7, 17)):
                    for output, ref in zip(actual, expected):
                        output, ref = output[e, :valid].contiguous(), ref[e, :valid].contiguous()
                        if output.dtype == torch.float8_e4m3fn:
                            output, ref = output.view(torch.uint8), ref.view(torch.uint8)
                        assert torch.equal(output, ref), (n, limit, getattr(masked, "func", masked).__name__)
                # Omitted expected_m and zero hint both preserve valid output rows.
                if n == 48 and limit is None:
                    for hint in (None, 0):
                        other = masked(x, masked_m=counts, expected_m=hint, **kwargs)
                        other = other[0] if isinstance(other, tuple) else other
                        assert torch.equal(other[3].view(torch.uint8), actual[0][3].view(torch.uint8))
                print(f'PASS masked activation N={n} limit={limit} api={getattr(masked, "func", masked).__name__} kwargs={kwargs}')
    # No host count readback is needed for all-empty experts or empty capacities.
    for shape in ((4, 17, 256), (4, 0, 96), (0, 17, 256)):
        x = torch.zeros(shape, device='cuda', dtype=torch.bfloat16)
        empty = torch.zeros(shape[0], device='cuda', dtype=torch.int32)
        for masked in (partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.BF16),
                       partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.FP8_CHANNEL),
                       partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4),
                       partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP8)):
            result = masked(x, masked_m=empty, expected_m=0)
            output = result[0] if isinstance(result, tuple) else result
            assert output.shape[:2] == shape[:2]
            if isinstance(result, tuple) and result[1].dtype == torch.uint16:
                assert result[1].shape == (shape[0], shape[1], (shape[-1]//2+63)//64)
    print('PASS masked all-empty and zero-capacity inputs')
    for old in ('silu_and_mul_quant_fp8', 'silu_and_mul_quant_mxfp4',
                'silu_and_mul_quant_mxfp4_ppu15', 'silu_and_mul_quant_mxfp8'):
        assert not hasattr(deep_gemm, old), old
    print('PASS removed old public activation names')


def test_masked_fp4_gemm_consumption():
    from deep_gemm.utils.math import per_token_cast_to_fp4, cast_back_from_fp4
    e, t, n = 3, 17, 128
    x = torch.randn(e, t, 2*n, device='cuda', dtype=torch.bfloat16)
    counts = torch.tensor([0, 7, t], device='cuda', dtype=torch.int32)
    weight = torch.randn(e, 64, n, device='cuda', dtype=torch.bfloat16)
    packed, scales = per_token_cast_to_fp4(weight.flatten(0,1), use_ue8m0=True, gran_k=32)
    raw = ((scales.float().view(torch.int32) >> 23) & 255).byte().reshape(e,64,n//32)
    rhs = deep_gemm.preprocess_weights_and_scales(
        deep_gemm.PreprocessMode.MXFP4, False, packed.view(torch.uint8).reshape(e,64,n//2), raw)
    ref_weight = cast_back_from_fp4(packed, scales, gran_k=32).reshape(e,64,n).float()
    for reorder in (False, True):
        data, scales = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, x, masked_m=counts, expected_m=1, reorder_scale=reorder)
        lhs = (data, scales)
        out = torch.empty(e,t,64,device='cuda',dtype=torch.bfloat16)
        deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked(lhs, rhs, None, out, counts, 8)
        for expert, valid in enumerate((0,7,t)):
            if not valid: continue
            reference_scale = reference(x[expert,:valid], True, 0.)[1]
            expected = (decode(data[expert,:valid], reference_scale, True) @ ref_weight[expert].T).bfloat16()
            diff = calc_diff(out[expert,:valid], expected).item()
            assert diff < .0015, diff
        print(f'PASS masked FP4 GEMM consumption {reorder=}')


def situ_reference(input, beta, linear_beta):
    gate, up = input.float().chunk(2, -1)
    gated = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * torch.tanh(up / linear_beta)
    return gated * up


def test_situ_activation():
    from quantization import quant_activation
    counts = torch.tensor([0, 1, 7, 17], device='cuda', dtype=torch.int32)
    for n in (2, 48, 128, 384):
        x = (torch.randn(4, 17, 2*n, device='cuda') * 8).bfloat16()
        x[2, 0].zero_()
        x[3, 0, :n] = 100
        x[3, 0, n:] = -100
        for beta, linear_beta in ((4., 25.), (1., None)):
            value = situ_reference(x, beta, linear_beta)
            for suffix, kwargs in (('', {}), ('_post_per_token_quant_fp8', {'weight_inv_scale': .03125}),
                                   ('_post_quant_mxfp4', {'reorder_scale': False}),
                                   ('_post_quant_mxfp4', {}), ('_post_quant_mxfp8', {})):
                quant = {'': deep_gemm.QuantMode.BF16, '_post_per_token_quant_fp8': deep_gemm.QuantMode.FP8_CHANNEL, '_post_quant_mxfp4': deep_gemm.QuantMode.MXFP4, '_post_quant_mxfp8': deep_gemm.QuantMode.MXFP8}[suffix]
                dense = partial(activation_api, deep_gemm.ActivationMode.SITU, quant)
                masked = dense
                actual = dense(x, beta=beta, linear_beta=linear_beta, **kwargs)
                if suffix == '':
                    expected = value.bfloat16()
                    diff = calc_diff(actual, expected).item()
                    assert diff < .0015, diff
                elif suffix == '_post_per_token_quant_fp8':
                    q, scales = quant_activation(value, .03125)
                    torch.testing.assert_close(actual[1], scales, rtol=2e-5, atol=1e-12)
                    diff = calc_diff(actual[0].float()*actual[1], q.float()*scales).item()
                    assert diff < .0015, diff
                else:
                    fp4 = suffix == '_post_quant_mxfp4'
                    ref_data, raw = reference(x, fp4, 1., value=value)
                    data, scales = actual
                    if fp4 and kwargs.get('reorder_scale', True):
                        assert scales.shape == (4, 17, (n+63)//64)
                        # Materialize packed M-major pairs to decode logical group32 scales.
                        raw_actual = scales.to(torch.int32)
                        raw_actual = torch.stack((raw_actual & 255, raw_actual >> 8), -1).flatten(-2)[..., :(n+31)//32].byte()
                    else:
                        raw_actual = scales
                    assert torch.equal(raw_actual, raw), (n, beta, suffix)
                    diff = calc_diff(decode(data, raw_actual, fp4), decode(ref_data, raw, fp4)).item()
                    assert diff < .0015, diff
                valid_output = masked(x, masked_m=counts, beta=beta, linear_beta=linear_beta, expected_m=1, **kwargs)
                valid_output = valid_output if isinstance(valid_output, tuple) else (valid_output,)
                all_output = actual if isinstance(actual, tuple) else (actual,)
                for e, valid in enumerate((0, 1, 7, 17)):
                    for output, ref in zip(valid_output, all_output):
                        output, ref = output[e, :valid], ref[e, :valid]
                        if output.dtype == torch.float8_e4m3fn:
                            output, ref = output.view(torch.uint8), ref.view(torch.uint8)
                        assert torch.equal(output, ref), (n, beta, suffix)
                # Exercise the rank-2 dense wrapper as well.
                flat = dense(x.flatten(0,1), beta=beta, linear_beta=linear_beta, **kwargs)
                flat = flat if isinstance(flat, tuple) else (flat,)
                for output, ref in zip(flat, all_output):
                    output, ref = output.reshape(ref.shape), ref
                    if output.dtype == torch.float8_e4m3fn:
                        output, ref = output.view(torch.uint8), ref.view(torch.uint8)
                    assert torch.equal(output, ref)
                print(f'PASS SiTU N={n} beta={beta} linear_beta={linear_beta} api={getattr(dense, "func", dense).__name__} kwargs={kwargs}')
    for shape in ((0, 256), (4, 0, 256), (0, 17, 256)):
        x = torch.empty(shape, device='cuda', dtype=torch.bfloat16)
        if len(shape) == 2:
            result = activation_api(deep_gemm.ActivationMode.SITU, deep_gemm.QuantMode.BF16, x, beta=4.0, linear_beta=25.0)
        else:
            result = activation_api(deep_gemm.ActivationMode.SITU, deep_gemm.QuantMode.BF16, x, masked_m=torch.zeros(shape[0], device='cuda', dtype=torch.int32), beta=4.0)
        assert result.shape == (*shape[:-1], 128)
    print('PASS SiTU empty inputs')



def test_mxfp4_pipeline():
    # Exercise the 256-column boundary, partial groups/bytes, and ping-pong reuse.
    counts = torch.tensor([0, 3, 9], device='cuda', dtype=torch.int32)
    for n in (10, 34, 254, 256, 258, 512, 2048):
        x = (torch.randn(3, 9, 2*n, device='cuda') * 4).bfloat16()
        for situ in (False, True):
            dense = partial(activation_api, deep_gemm.ActivationMode.SITU, deep_gemm.QuantMode.MXFP4) if situ else partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4)
            masked = partial(activation_api, deep_gemm.ActivationMode.SITU, deep_gemm.QuantMode.MXFP4) if situ else partial(activation_api, deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4)
            params = {'beta': 4., 'linear_beta': 25.} if situ else {'swiglu_limit': 2.1}
            data, raw = dense(x, reorder_scale=False, **params)
            if situ:
                value = situ_reference(x, 4., 25.)
                ref_data, ref_raw = reference(x, True, 1., value=value)
            else:
                ref_data, ref_raw = reference(x, True, 2.1)
            assert torch.equal(raw, ref_raw), (n, situ, 'scale')
            check(decode(data, raw, True), decode(ref_data, ref_raw, True), f'pipeline {n=} {situ=}')
            packed, reordered = dense(x, **params)
            assert torch.equal(data, packed)
            _, layout_ref = deep_gemm.preprocess_weights_and_scales(
                deep_gemm.PreprocessMode.MXFP4, False, weight_scale=raw)
            assert torch.equal(reordered, layout_ref)
            for reorder in (False, True):
                aq, sf = masked(x, masked_m=counts, expected_m=1, reorder_scale=reorder, **params)
                expected_sf = reordered if reorder else raw
                for e, valid in enumerate((0, 3, 9)):
                    assert torch.equal(aq[e, :valid], data[e, :valid]), (n, situ, reorder, 'codes')
                    assert torch.equal(sf[e, :valid], expected_sf[e, :valid]), (n, situ, reorder, 'masked scales')
        if n == 256:
            # Contiguous storage with a two-byte offset must select scalar loads.
            storage = torch.empty(x.numel()+1, device='cuda', dtype=torch.bfloat16)
            view = storage[1:].view_as(x)
            view.copy_(x)
            assert view.is_contiguous() and view.data_ptr() % 16 != 0
            for limit in (None, 2.1):
                aligned = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, x, swiglu_limit=limit)
                unaligned = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, view, swiglu_limit=limit)
                assert all(torch.equal(a,b) for a,b in zip(aligned,unaligned))
        # Natural scales also support more than one leading batch dimension.
        rank4 = x.reshape(1,3,9,2*n)
        actual = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, rank4, reorder_scale=False)
        expected = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, x, reorder_scale=False)
        assert all(torch.equal(a.reshape(b.shape), b) for a,b in zip(actual,expected))
    print('PASS MXFP4 pipeline tails, scale layouts, unaligned inputs and masked reuse')


def test_mxfp8_pipeline():
    counts = torch.tensor([0, 3, 9], device='cuda', dtype=torch.int32)
    for n in (17, 255, 256, 257, 768):
        x = (torch.randn(3, 9, 2*n, device='cuda') * 4).bfloat16()
        for situ, limit in ((False, None), (False, 2.1), (True, None)):
            fn = partial(activation_api, deep_gemm.ActivationMode.SITU) if situ else partial(activation_api, deep_gemm.ActivationMode.SILU)
            params = {'beta': 4., 'linear_beta': 25.} if situ else {'swiglu_limit': limit}
            data, scales = fn(deep_gemm.QuantMode.MXFP8, x, **params)
            value = situ_reference(x, 4., 25.) if situ else activation_reference(x, limit or 0.)
            ref_data, ref_scales = reference(x, False, 0., value=value)
            assert torch.equal(scales, ref_scales)
            check(decode(data, scales, False), decode(ref_data, ref_scales, False),
                  f'MXFP8 pipeline {n=} {situ=} {limit=}')
            aq, sf = fn(deep_gemm.QuantMode.MXFP8, x, masked_m=counts, expected_m=1, **params)
            for e, valid in enumerate((0, 3, 9)):
                assert torch.equal(aq[e, :valid].view(torch.uint8), data[e, :valid].view(torch.uint8))
                assert torch.equal(sf[e, :valid], scales[e, :valid])
            if n == 256:
                storage = torch.empty(x.numel()+1, device='cuda', dtype=torch.bfloat16)
                view = storage[1:].view_as(x)
                view.copy_(x)
                uq, us = fn(deep_gemm.QuantMode.MXFP8, view, **params)
                assert torch.equal(uq.view(torch.uint8), data.view(torch.uint8))
                assert torch.equal(us, scales)
    print('PASS MXFP8 pipeline tails, odd row strides, unaligned inputs and masked reuse')


def test_fp8_channel_vec8():
    from quantization import quant_activation
    counts = torch.tensor([0, 3, 9], device='cuda', dtype=torch.int32)
    for n in (17, 255, 257, 768, 1280, 4096, 8448):
        # Offset by one BF16 element to exercise the unaligned vector-load fallback.
        storage = (torch.randn(3 * 9 * 2 * n + 1, device='cuda') * 4).bfloat16()
        x = storage[1:].view(3, 9, 2 * n)
        x[1, 0].zero_()
        x[2, 0, n - 1] = 20
        x[2, 0, 2 * n - 1] = 32
        for situ in (False, True):
            fn = partial(activation_api, deep_gemm.ActivationMode.SITU) if situ else partial(activation_api, deep_gemm.ActivationMode.SILU)
            params = {'beta': 4., 'linear_beta': 25.} if situ else {'swiglu_limit': 2.1}
            value = situ_reference(x, 4., 25.) if situ else activation_reference(x, 2.1)
            ref_q, ref_s = quant_activation(value, .03125)
            q, scale = fn(deep_gemm.QuantMode.FP8_CHANNEL, x, weight_inv_scale=0.03125, **params)
            mq, ms = fn(deep_gemm.QuantMode.FP8_CHANNEL, x, weight_inv_scale=0.03125, masked_m=counts, expected_m=1, **params)
            torch.testing.assert_close(scale, ref_s, rtol=2e-6, atol=1e-12)
            check(q.float() * scale, ref_q.float() * ref_s, f'channel vec8 N={n} situ={situ}')
            for e, valid in enumerate((0, 3, 9)):
                assert torch.equal(q[e, :valid].view(torch.uint8), mq[e, :valid].view(torch.uint8))
                assert torch.equal(scale[e, :valid], ms[e, :valid])
    print('PASS channel vector tails, unaligned input, wide rows and masked loops')


def test_fp8_block_activation():
    mode = deep_gemm.QuantMode.FP8_BLOCK
    counts = torch.tensor([0, 3, 9], device='cuda', dtype=torch.int32)
    for n in (128, 256, 384, 768, 2048):
        storage = (torch.randn(3 * 9 * 2 * n + 1, device='cuda') * 4).bfloat16()
        x = storage[1:].view(3, 9, 2 * n)
        x[1, 0].zero_()
        # Different group amplitudes expose scale or group/row permutations.
        for g in range(n // 128):
            x[..., n + g * 128:n + (g + 1) * 128] *= 2. ** (g % 5 - 2)
        for situ in (False, True):
            fn = partial(activation_api, deep_gemm.ActivationMode.SITU) if situ else partial(activation_api, deep_gemm.ActivationMode.SILU)
            for limit in ((0.,) if situ else (0., 1.003, 2.1)):
                params = {'beta': 4., 'linear_beta': 25.} if situ else {'swiglu_limit': limit}
                value = situ_reference(x, 4., 25.) if situ else activation_reference(x, limit)
                grouped = value.reshape(3, 9, n // 128, 128)
                amax = grouped.abs().amax(-1).clamp_min(1e-10)
                ref_s = amax * (1. / 448.)
                ref_q = (grouped * (448. / amax).unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn).reshape(3, 9, n)
                q, scale = fn(mode, x, **params)
                aligned_q, aligned_scale = fn(mode, x.clone(), **params)
                assert torch.equal(q.view(torch.uint8), aligned_q.view(torch.uint8))
                assert torch.equal(scale, aligned_scale)
                bf16 = fn(deep_gemm.QuantMode.BF16, x, **params)
                assert torch.equal(bf16, fn(deep_gemm.QuantMode.BF16, x.clone(), **params))
                check(bf16.float(), value, f'BF16 vec8 N={n} situ={situ} limit={limit}')
                assert q.shape == (3, 9, n) and scale.shape == (3, 9, n // 128)
                assert q.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
                assert scale.is_contiguous()
                torch.testing.assert_close(scale, ref_s, rtol=2e-6, atol=1e-12)
                actual = q.float().reshape_as(grouped) * scale.unsqueeze(-1)
                expected = ref_q.float().reshape_as(grouped) * ref_s.unsqueeze(-1)
                check(actual, expected, f'FP8 block N={n} situ={situ} limit={limit}')
                mq, ms = fn(mode, x, masked_m=counts, expected_m=1, **params)
                assert ms.shape == scale.shape and ms.stride() == (n // 128 * 12, 1, 12)
                for e, valid in enumerate((0, 3, 9)):
                    assert torch.equal(q[e, :valid].view(torch.uint8), mq[e, :valid].view(torch.uint8))
                    assert torch.equal(scale[e, :valid], ms[e, :valid])
                    assert torch.count_nonzero(ms[e, valid:]).item() == 0
                dq, ds = fn(mode, x[2], **params)
                assert torch.equal(dq.view(torch.uint8), q[2].view(torch.uint8))
                assert torch.equal(ds, scale[2])
    for shape in ((3, 0, 256), (0, 9, 256)):
        x = torch.empty(shape, dtype=torch.bfloat16, device='cuda')
        for masked in (False, True):
            opts = {'masked_m': torch.zeros(shape[0], dtype=torch.int32, device='cuda')} if masked else {}
            q, scale = activation_api(deep_gemm.ActivationMode.SILU, mode, x, **opts)
            assert q.shape == (*shape[:-1], 128) and scale.shape == (*shape[:-1], 1)
    for n, opts in ((129, {}), (128, {'weight_inv_scale': .5}), (128, {'reorder_scale': False})):
        try:
            activation_api(deep_gemm.ActivationMode.SILU, mode, torch.zeros(2, 2 * n, device='cuda', dtype=torch.bfloat16), **opts)
        except RuntimeError:
            pass
        else:
            raise AssertionError((n, opts))
    print('PASS FP8 block scale layout, masked loops, empty shapes and rejection paths')


def test_unified_api_contract():
    x = torch.zeros(2, 128, device='cuda', dtype=torch.bfloat16)
    silu, situ = deep_gemm.ActivationMode.SILU, deep_gemm.ActivationMode.SITU
    bf16 = deep_gemm.QuantMode.BF16
    for activation, options in ((silu, {'activation_alpha': 1.}),
                                 (deep_gemm.ActivationMode.SILU_OAI, {'activation_alpha': 0.}),
                                 (silu, {'beta': 4.}), (silu, {'linear_beta': 2.}),
                                 (situ, {}), (situ, {'beta': 4., 'swiglu_limit': 0.}),
                                 (situ, {'beta': 0.}), (silu, {'expected_m': 1}),
                                 (silu, {'weight_inv_scale': 2.}), (silu, {'reorder_scale': False})):
        try:
            deep_gemm.activation_and_mul(activation, bf16, x, **options)
        except (RuntimeError, TypeError):
            pass
        else:
            raise AssertionError((activation, options))
    for args in ((x,), (silu, x), (None, bf16, x), (silu, None, x)):
        try:
            deep_gemm.activation_and_mul(*args)
        except TypeError:
            pass
        else:
            raise AssertionError('activation_mode and quant_mode must be supplied')
    actual = deep_gemm.activation_and_mul(activation_mode=silu, quant_mode=bf16, input=x)
    assert torch.equal(actual, deep_gemm.activation_and_mul(silu, bf16, x))
    for old in ('ActivationQuantMode', 'silu_and_mul', 'situ_and_mul'):
        assert not hasattr(deep_gemm, old)
        assert not hasattr(deep_gemm._C, old)
    print('PASS unified activation API validation and removed bindings')


def test_bf16_clamp_boundary():
    # Only the clamp boundary rounds to BF16: 1.003 becomes 1.0.
    x = torch.full((1, 256), 2., device='cuda', dtype=torch.bfloat16)
    x[0, 128] = .1279296875
    data, scales = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, x, swiglu_limit=1.003, reorder_scale=False)
    expected, expected_scales = reference(x, True, 1.003)
    assert torch.equal(data, expected) and torch.equal(scales, expected_scales)
    assert (data[0, 0] & 15).item() == 1
    for mode in (deep_gemm.QuantMode.BF16, deep_gemm.QuantMode.FP8_CHANNEL,
                 deep_gemm.QuantMode.MXFP4, deep_gemm.QuantMode.MXFP8):
        actual = activation_api(deep_gemm.ActivationMode.SILU, mode, x, swiglu_limit=1.003)
        rounded = activation_api(deep_gemm.ActivationMode.SILU, mode, x, swiglu_limit=1.0)
        if mode == deep_gemm.QuantMode.BF16:
            assert torch.equal(actual, rounded)
        else:
            for a, b in zip(actual, rounded):
                if a.dtype == torch.float8_e4m3fn:
                    a, b = a.view(torch.uint8), b.view(torch.uint8)
                assert torch.equal(a, b)
    print('PASS BF16 clamp boundary with FP32 activation intermediates')


def test_mxfp4_fp32_rounding():
    # SiLU(1.5)*0.611328125 is ~0.749709: FP32 rounds to FP4 0.5,
    # whereas BF16 intermediate rounding hits the 0.75 tie and produces 1.0.
    x = torch.empty(1, 256, device='cuda', dtype=torch.bfloat16)
    x[:, :128] = 32
    x[:, 128:] = .1875  # Other elements are exactly 6, fixing E8M0 scale to 1.
    x[0, 0] = 1.5
    x[0, 128] = .611328125
    data, scales = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, x, reorder_scale=False)
    assert (scales == 127).all()
    assert (data[0, 0] & 15).item() == 1
    ref_data, ref_scales = reference(x, True, 0.)
    assert torch.equal(data, ref_data) and torch.equal(scales, ref_scales)
    print('PASS MXFP4 FP32 intermediates near the 0.75 rounding boundary')


def test_scale_arithmetic():
    # Large positive gates make sigmoid exactly 1, isolating scale arithmetic.
    amplitudes = torch.tensor([0., 2. ** -60, 2. ** -16, 1., 3., 2. ** 50], device='cuda')
    pattern = torch.tensor([0., .25, .5, 1., -.25, -.5, -1., 1.], device='cuda').repeat(16)
    x = torch.empty(len(amplitudes), 256, device='cuda', dtype=torch.bfloat16)
    x[:, :128] = 32
    x[:, 128:] = amplitudes[:, None] * pattern
    value = x[:, 128:].float() * 32
    amax = value.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    expected_scale = amax * (1. / 448.)
    expected_q = (value * (448. / amax)).clamp(-448, 448).to(torch.float8_e4m3fn)
    q, scale = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.FP8_CHANNEL, x)
    assert torch.equal(scale, expected_scale)
    assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
    folded_q, folded_scale = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.FP8_CHANNEL, x, weight_inv_scale=0.125)
    assert torch.equal(q.view(torch.uint8), folded_q.view(torch.uint8))
    assert torch.equal(folded_scale, expected_scale * .125)
    # Overflowing BF16 products produce E8M0 exponent 255 rather than clamping
    # to 254. This checks the scale encoding, not accuracy of nonfinite data.
    overflow = torch.full((1, 256), 2. ** 70, device='cuda', dtype=torch.bfloat16)
    _, scales = activation_api(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.MXFP4, overflow, reorder_scale=False)
    assert (scales == 255).all()
    print('PASS FP8 scale/inverse arithmetic, zero/tiny rows, and unclamped MXFP4 exponent')


def test_launch_parameter_reuse():
    # Reuse JIT specializations with changing pointers and scalar/mask parameters.
    # This catches stale fields or mismatched host/device argument layouts.
    from quantization import quant_activation
    counts = torch.tensor([0, 2, 5], device='cuda', dtype=torch.int32)
    for step in range(4):
        x = (torch.randn(3, 5, 512, device='cuda') * (step + 1)).bfloat16()
        inverse = 2. ** (step - 2)
        for situ in (False, True):
            params = {'beta': float(step + 1), 'linear_beta': float(step + 3)} if situ else {'swiglu_limit': float(step)}
            fn = partial(activation_api, deep_gemm.ActivationMode.SITU) if situ else partial(activation_api, deep_gemm.ActivationMode.SILU)
            value = situ_reference(x, params['beta'], params['linear_beta']) if situ else activation_reference(x, params['swiglu_limit'])
            expected_q, expected_scale = quant_activation(value, inverse)
            for masked in (False, True):
                mask = {'masked_m': counts, 'expected_m': step} if masked else {}
                q, scale = fn(deep_gemm.QuantMode.FP8_CHANNEL, x, weight_inv_scale=inverse, **params, **mask)
                for e, valid in enumerate((0, 2, 5) if masked else (5, 5, 5)):
                    if valid:
                        check(q[e, :valid].float() * scale[e, :valid],
                              expected_q[e, :valid].float() * expected_scale[e, :valid],
                              f'launch parameters step={step} situ={situ} masked={masked}')
    print('PASS activation parameter reuse across JIT launches')


def assert_masked_rows_equal(masked, dense, counts):
    dense_outputs = dense if isinstance(dense, tuple) else (dense,)
    masked_outputs = masked if isinstance(masked, tuple) else (masked,)
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        for output, ref in zip(masked_outputs, dense_outputs):
            output, ref = output[expert, :count], ref[expert, :count]
            # Only FP8 needs a byte comparison. Scale tensors may have singleton
            # or empty axes whose strides contiguous() deliberately preserves;
            # reinterpreting those FP32/uint16 tensors as bytes is invalid.
            if output.dtype == torch.float8_e4m3fn:
                output, ref = output.view(torch.uint8), ref.view(torch.uint8)
            assert torch.equal(output, ref), 'masked activation output mismatch'


def int8_channel_reference(value):
    amax = value.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    scale = amax * (1.0 / 127.0)
    codes = (value * (127.0 / amax)).round().to(torch.int8)
    return codes, scale


def test_int8_channel_activation():
    A, Q = deep_gemm.ActivationMode, deep_gemm.QuantMode
    counts = torch.tensor([0, 2, 5], device='cuda', dtype=torch.int32)
    for n in (17, 512, 8448):
        x = torch.randn(3, 5, 2*n, device='cuda', generator=torch.Generator(device='cuda').manual_seed(91)).bfloat16()
        x[1, 0].zero_()
        gate, up = x.float().chunk(2, -1)
        b = torch.tensor(2.1, dtype=torch.bfloat16).item()
        g, u = gate.clamp(max=b), up.clamp(-b, b)
        for a, kwargs, y in (
            (A.SILU, {}, F.silu(gate) * up),
            (A.SILU_STEP, dict(swiglu_limit=2.1), F.silu(gate).clamp(max=b) * u),
            (A.SITU, dict(beta=4.), situ_reference(x, 4., None)),
            (A.SILU_OAI, dict(swiglu_limit=2.1), g * torch.sigmoid(1.702*g) * (u+1)),
        ):
            codes, scale = int8_channel_reference(y)
            dense = activation_api(a, Q.INT8_CHANNEL, x, **kwargs)
            q, sf = dense
            torch.testing.assert_close(sf, scale, rtol=2e-6, atol=1e-16)
            torch.testing.assert_close(q, codes, rtol=0, atol=0)
            masked = activation_api(a, Q.INT8_CHANNEL, x, masked_m=counts, expected_m=1, **kwargs)
            assert_masked_rows_equal(masked, dense, counts.tolist())
            if a == A.SILU_OAI and n == 512:
                # Guard against accidentally introducing MegaMoE's BF16 scratch rounding.
                rounded = y.bfloat16().float()
                rounded_codes, _ = int8_channel_reference(rounded)
                assert (codes != rounded_codes).any()
                ids = torch.arange(15, device='cuda', dtype=torch.int32).reshape(3, 5) - 4
                routed = activation_api(a, Q.INT8_CHANNEL, x, route_ids=ids, **kwargs)
                for actual, expected in zip(routed, dense):
                    assert torch.equal(actual[ids >= 0], expected[ids >= 0])

    # sigmoid(32) rounds to one. Pin the row scale to 32 for exact half ties.
    x = torch.tensor([[32.]*6 + [126., .5, 1.5, -2.5, -3.5, -1.]], device='cuda', dtype=torch.bfloat16)
    q, sf = activation_api(A.SILU_OAI, Q.INT8_CHANNEL, x, activation_alpha=1.)
    assert sf.item() == 32. and q.tolist() == [[127, 2, 2, -2, -2, 0]]
    x = torch.empty(0, 34, device='cuda', dtype=torch.bfloat16)
    q, sf = activation_api(A.SILU_OAI, Q.INT8_CHANNEL, x)
    assert q.shape == (0, 17) and sf.shape == (0, 1)


def test_oai_activation():
    A, Q = deep_gemm.ActivationMode, deep_gemm.QuantMode
    counts = torch.tensor([0, 2, 5], device='cuda', dtype=torch.int32)
    x = torch.linspace(-4, 4, 3*5*768, device='cuda').bfloat16().reshape(3, 5, 768)
    gate, up = x.float().chunk(2, -1)
    b = torch.tensor(2.1, dtype=torch.bfloat16).item()
    g, u = gate.clamp(max=b), up.clamp(-b, b)
    y = g * torch.sigmoid(.25*g) * (u+1)
    for mode in (Q.BF16, Q.FP8_CHANNEL, Q.FP8_BLOCK, Q.MXFP4, Q.MXFP8):
        fn = partial(activation_api, A.SILU_OAI, mode, x, activation_alpha=.25, swiglu_limit=2.1)
        opts = dict(reorder_scale=False) if mode == Q.MXFP4 else {}
        dense = fn(**opts)
        assert_masked_rows_equal(fn(masked_m=counts, expected_m=1, **opts), dense, counts.tolist())
        if mode == Q.BF16:
            check(dense.float(), y, 'OAI BF16')
        elif mode in (Q.MXFP4, Q.MXFP8):
            codes, scales = reference(x, mode == Q.MXFP4, 0., y)
            assert torch.equal(dense[1], scales)
            assert torch.equal(dense[0].view(torch.uint8), codes.view(torch.uint8))
        else:
            grouped = y.unflatten(-1, (-1, 128 if mode == Q.FP8_BLOCK else 384))
            scale = grouped.abs().amax(-1).clamp_min(1e-10) / 448.
            torch.testing.assert_close(dense[1], scale, rtol=2e-6, atol=1e-12)
            check(dense[0].float().reshape_as(grouped) * dense[1].unsqueeze(-1), grouped, 'OAI FP8')


def test_checkin_activation(args, check_accuracy=True):
    from quantization import quant_activation

    mode_name = args['quant_mode']
    mode = getattr(deep_gemm.QuantMode, mode_name)
    situ = args['activation'] == 'situ'
    if args['activation'] not in ('silu', 'situ', 'silu_step', 'silu_oai'):
        raise ValueError('activation must be silu, situ, silu_step or silu_oai')
    fn = partial(activation_api, getattr(deep_gemm.ActivationMode, args['activation'].upper()))
    n = 256 if mode_name == 'FP8_BLOCK' else 128
    x = (torch.randn(3, 7, 2 * n, device='cuda') * 4).bfloat16()
    x[1, 0].zero_()
    counts = torch.tensor([0, 1, 7], device='cuda', dtype=torch.int32)
    opts = {'beta': 4., 'linear_beta': 25.} if situ else {'swiglu_limit': 2.}
    if 'activation_alpha' in args:
        opts['activation_alpha'] = args['activation_alpha']
    if mode_name == 'MXFP4':
        opts['reorder_scale'] = bool(args.get('reorder_scale', 1))
    if mode_name == 'FP8_CHANNEL':
        opts['weight_inv_scale'] = .03125
    dense = fn(mode, x, **opts)
    masked = fn(mode, x, masked_m=counts, expected_m=1, **opts)
    if not check_accuracy:
        return
    value = situ_reference(x, 4., 25.) if situ else activation_reference(x, 2.)
    if args['activation'] == 'silu_step':
        gate, up = x.float().chunk(2, -1)
        value = F.silu(gate).clamp(max=2.) * up.clamp(-2., 2.)
    elif args['activation'] == 'silu_oai':
        gate, up = x.float().chunk(2, -1)
        gate = gate.clamp(max=2.)
        alpha = args.get('activation_alpha', 1.702)
        value = gate * torch.sigmoid(alpha * gate) * (up.clamp(-2., 2.) + 1.)
    if mode_name == 'BF16':
        actual, expected = dense, value.bfloat16()
    elif mode_name == 'INT8_CHANNEL':
        q, scale = int8_channel_reference(value)
        torch.testing.assert_close(dense[1], scale, rtol=2e-6, atol=1e-16)
        torch.testing.assert_close(dense[0], q, rtol=0, atol=0)
        actual, expected = dense[0].float() * dense[1], q.float() * scale
    elif mode_name == 'FP8_CHANNEL':
        q, scale = quant_activation(value, .03125)
        torch.testing.assert_close(dense[1], scale, rtol=2e-5, atol=1e-12)
        actual, expected = dense[0].float() * dense[1], q.float() * scale
    elif mode_name == 'FP8_BLOCK':
        grouped = value.reshape(3, 7, n // 128, 128)
        amax = grouped.abs().amax(-1).clamp_min(1e-10)
        scale = amax * (1. / 448.)
        q = (grouped * (448. / amax).unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
        torch.testing.assert_close(dense[1], scale, rtol=2e-6, atol=1e-12)
        actual = dense[0].float().reshape_as(grouped) * dense[1].unsqueeze(-1)
        expected = q.float() * scale.unsqueeze(-1)
    else:
        fp4 = mode_name == 'MXFP4'
        ref_data, raw = reference(x, fp4, 2., value=value)
        scales = dense[1]
        if fp4 and opts.get('reorder_scale', True):
            packed = scales.to(torch.int32)
            scales = torch.stack((packed & 255, packed >> 8), -1).flatten(-2)[..., :n // 32].byte()
        assert torch.equal(scales, raw), f'{mode_name}: scale mismatch'
        actual, expected = decode(dense[0], scales, fp4), decode(ref_data, raw, fp4)
    diff = float(calc_diff(actual, expected))
    assert torch.isfinite(actual).all() and diff < .0015, f'{mode_name}: {diff=}'
    assert_masked_rows_equal(masked, dense, (0, 1, 7))
    print(f'Passed activation={args["activation"]}, mode={mode_name}, masked/dense, {diff=}')


def test_step_and_route_ids():
    from quantization import quant_activation
    for activation in (deep_gemm.ActivationMode.SILU, deep_gemm.ActivationMode.SITU,
                       deep_gemm.ActivationMode.SILU_STEP):
        for mode in (deep_gemm.QuantMode.BF16, deep_gemm.QuantMode.FP8_CHANNEL,
                     deep_gemm.QuantMode.FP8_BLOCK, deep_gemm.QuantMode.MXFP4, deep_gemm.QuantMode.MXFP8):
            for n in ((384,) if mode == deep_gemm.QuantMode.FP8_BLOCK else (34, 256)):
                # Nonaligned input exercises the guarded loading path.
                x = (torch.randn(2 * 19 * 2 * n + 1, device='cuda') * 4).bfloat16()[1:].view(2, 19, 2*n)
                opts = {'beta': 4., 'linear_beta': 25.} if activation == deep_gemm.ActivationMode.SITU else {'swiglu_limit': 1.003}
                gate, up = x.float().chunk(2, -1)
                if activation == deep_gemm.ActivationMode.SITU:
                    value = situ_reference(x, 4., 25.)
                elif activation == deep_gemm.ActivationMode.SILU_STEP:
                    value = F.silu(gate).clamp(max=1.) * up.clamp(-1., 1.)
                else:
                    value = activation_reference(x, 1.003)
                for reorder in ((False, True) if mode == deep_gemm.QuantMode.MXFP4 else (None,)):
                    options = dict(opts)
                    if reorder is not None:
                        options['reorder_scale'] = reorder
                    api = partial(deep_gemm.activation_and_mul, activation, mode)
                    dense = api(x, **options)
                    ids = torch.arange(38, device='cuda', dtype=torch.int32).view(2, 19) % 4 - 1
                    valid = ids >= 0
                    routed = api(x, route_ids=ids, **options)
                    def compare_valid(actual, expected, selected):
                        aa = actual if isinstance(actual, tuple) else (actual,)
                        bb = expected if isinstance(expected, tuple) else (expected,)
                        for a, b in zip(aa, bb):
                            if a.dtype == torch.float8_e4m3fn:
                                a, b = a.view(torch.uint8), b.view(torch.uint8)
                            if a.dtype == torch.uint16:
                                a, b = a.int(), b.int()
                            assert torch.equal(a[selected], b[selected])
                    compare_valid(routed, dense, valid)
                    counts = torch.tensor([0, 19], device='cuda', dtype=torch.int32)
                    masked = deep_gemm.activation_and_mul_masked(activation, mode, x, counts, expected_m=1, **options)
                    compare_valid(masked, dense, torch.arange(2, device='cuda')[:, None].expand(2, 19) == 1)
                    if mode == deep_gemm.QuantMode.BF16:
                        check(dense, value.bfloat16(), 'step BF16 reference')
                    elif mode == deep_gemm.QuantMode.FP8_CHANNEL:
                        q, sf = quant_activation(value)
                        torch.testing.assert_close(dense[1], sf, rtol=2e-5, atol=1e-12)
                        check(dense[0].float()*dense[1], q.float()*sf, 'step row FP8 reference')
                    elif mode == deep_gemm.QuantMode.FP8_BLOCK:
                        grouped = value.reshape(2, 19, n//128, 128)
                        amax = grouped.abs().amax(-1).clamp_min(1e-10)
                        sf = amax / 448.
                        q = (grouped * (448./amax)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
                        torch.testing.assert_close(dense[1], sf, rtol=2e-6, atol=1e-12)
                        check(dense[0].float().reshape_as(grouped)*dense[1][..., None], q.float()*sf[..., None], 'step block FP8 reference')
                    else:
                        fp4 = mode == deep_gemm.QuantMode.MXFP4
                        q, raw = reference(x, fp4, 0., value=value)
                        sf = dense[1]
                        if reorder:
                            packed = sf.to(torch.int32)
                            sf = torch.stack((packed & 255, packed >> 8), -1).flatten(-2)[..., :(n+31)//32].byte()
                        assert torch.equal(sf, raw)
                        check(decode(dense[0], sf, fp4), decode(q, raw, fp4), 'step MX reference')
                    # Route decisions must be read again on graph replay.
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        replayed = api(x, route_ids=ids, **options)
                    ids.fill_(-1)
                    graph.replay()
                    ids.fill_(0)
                    graph.replay()
                    torch.cuda.synchronize()
                    compare_valid(replayed, dense, torch.ones_like(ids, dtype=torch.bool))
    # Dense persistent slots: skipped rows must advance the async pipeline stage.
    for mode in (deep_gemm.QuantMode.BF16, deep_gemm.QuantMode.FP8_CHANNEL,
                 deep_gemm.QuantMode.FP8_BLOCK, deep_gemm.QuantMode.MXFP4, deep_gemm.QuantMode.MXFP8):
        x = torch.randn(2, 1031, 512, device='cuda', dtype=torch.bfloat16)
        ids = torch.arange(2062, device='cuda', dtype=torch.int32).view(2, 1031) % 3 - 1
        api = partial(deep_gemm.activation_and_mul, deep_gemm.ActivationMode.SILU_STEP, mode,
                      swiglu_limit=2.1)
        dense = api(x)
        routed = api(x, route_ids=ids)
        for a, b in zip(routed if isinstance(routed, tuple) else (routed,),
                        dense if isinstance(dense, tuple) else (dense,)):
            if a.dtype == torch.float8_e4m3fn:
                a, b = a.view(torch.uint8), b.view(torch.uint8)
            if a.dtype == torch.uint16:
                a, b = a.int(), b.int()
            assert torch.equal(a[ids >= 0], b[ids >= 0])
    x = torch.zeros(2, 128, device='cuda', dtype=torch.bfloat16)
    for ids in (torch.zeros(2, dtype=torch.int32), torch.zeros(2, device='cuda'),
                torch.zeros(3, device='cuda', dtype=torch.int32),
                torch.zeros(4, device='cuda', dtype=torch.int32)[::2]):
        try:
            deep_gemm.activation_and_mul(deep_gemm.ActivationMode.SILU, deep_gemm.QuantMode.BF16, x, route_ids=ids)
        except RuntimeError:
            pass
        else:
            raise AssertionError('invalid route_ids accepted')
    empty = x[:0]
    assert deep_gemm.activation_and_mul(deep_gemm.ActivationMode.SILU_STEP, deep_gemm.QuantMode.BF16,
                                       empty, route_ids=torch.empty(0, device='cuda', dtype=torch.int32)).shape == (0, 64)
    print('PASS SILU_STEP, route_ids, masked low hints, graph replay and route validation')


if __name__ == '__main__':
    torch.manual_seed(13)
    test_unified_api_contract()
    test_int8_channel_activation()
    test_oai_activation()
    test_step_and_route_ids()
    test_scale_arithmetic()
    test_mxfp4_fp32_rounding()
    test_bf16_clamp_boundary()
    test_launch_parameter_reuse()
    test_bf16_activation()
    test_fp8_channel_activation()
    test_fp8_channel_vec8()
    test_fp8_block_activation()
    test_situ_activation()
    test_mx_activation()
    test_mxfp4_pipeline()
    test_mxfp8_pipeline()
    test_fp4_gemm_consumption()
    test_masked_activation()
    test_masked_fp4_gemm_consumption()
    test_per_token_cast_to_fp4()
