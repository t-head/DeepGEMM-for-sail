"""First-order BF16 Linear training on PPU 1.5."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from . import _C


@lru_cache(maxsize=None)
def _bias_stream(device):
    return torch.cuda.Stream(device=device)


def _bias_grad(grad, concurrent=False):
    result = _C._bf16_linear_bias_grad(grad, concurrent)
    if result is not None:
        return result
    return grad.sum(0, dtype=grad.dtype)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, output):
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None,
                              weight if ctx.needs_input_grad[0] else None)
        return output.detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        # Only the matrix products require contiguous inputs.
        matrix_grad = grad.contiguous() if x is not None or weight is not None else grad
        dx = dw = db = None
        if x is not None and weight is not None:
            # The small reduction grid needs enough concurrent GEMM work to hide its latency.
            m, k = x.shape
            n = weight.size(0)
            if (ctx.needs_input_grad[2] and 1024 <= m <= 131072 and
                    4096 <= k <= 32768 and 4096 <= n <= 32768 and k % 256 == n % 256 == 0 and
                    (k <= n or (k >= 2 * n and n <= 8192)) and
                    not torch.cuda.is_current_stream_capturing()):
                current = torch.cuda.current_stream(grad.device)
                stream = _bias_stream(grad.device)
                stream.wait_stream(current)
                dx, dw = _C.bf16_linear_backward(matrix_grad, x, weight)
                with torch.cuda.stream(stream):
                    db = _bias_grad(grad, concurrent=k >= 5120 and (m >= 4096 or k == n))
                current.wait_stream(stream)
                db.record_stream(current)
                return dx, dw, db, None
            dx, dw = _C.bf16_linear_backward(matrix_grad, x, weight)
        elif weight is not None:
            dx = grad.new_empty((grad.size(0), weight.size(1)))
            torch.mm(matrix_grad, weight, out=dx)
        elif x is not None:
            dw = grad.new_empty((grad.size(1), x.size(1)))
            _C.bf16_gemm_tn(matrix_grad, x, dw)
        if ctx.needs_input_grad[2]:
            db = _bias_grad(grad)
        return dx, dw, db, None


def bf16_linear(x, weight, bias=None):
    """Apply a BF16 linear projection to a contiguous 2-D input."""
    if x.size(0) < 1024 and x.requires_grad and weight.requires_grad and torch.is_grad_enabled():
        return _C._short_linear(x, weight, bias)
    # Enqueue the kernel before autograd bookkeeping. Only the fresh output
    # aliases the detached tensor, keeping in-place consumers supported.
    output = _C._bf16_linear_forward(x, weight, bias)
    return _Linear.apply(x, weight, bias, output)
