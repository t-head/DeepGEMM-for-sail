# BF16 linear training on M890

```python
import torch
import deep_gemm

def tensor(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

x, weight, bias = tensor(128, 5120), tensor(5120, 5120), tensor(5120)
y = deep_gemm.bf16_linear(x, weight, bias)
grad = torch.randn_like(y)
dx, dw, db = torch.autograd.grad(y, (x, weight, bias), grad)
dx, dw = deep_gemm.bf16_linear_backward(grad, x, weight)
```

| Tensor | Shape | Value |
| --- | --- | --- |
| x | M × K | Input |
| weight | N × K | Weight |
| bias | N | Optional bias |
| y | M × N | x @ weight.T plus optional bias |
| grad | M × N | Upstream gradient |
| dx | M × K | grad @ weight |
| dw | N × K | grad.T @ x |
| db | N | grad.sum(0) |

Pass contiguous BF16 tensors on the current M890. Flatten batch dimensions
before calling. Dimensions must be in `[0, INT32_MAX - 4096]`. The autograd
wrapper packs strided upstream gradients for matrix products and preserves
their original layout for bias reduction. The direct backward
call requires a contiguous gradient and returns only the two matrix gradients.
Both products accumulate in FP32. Only first-order differentiation is supported.
An enclosing autocast context does not change the BF16 contract. The
tiled forward reads bias in pairs. A contiguous bias starting at an odd
BF16 offset is copied to aligned storage on the caller stream. This does
not change the selected tile or require padding from the caller.

## Dispatch

The optimized schedule uses 39 CUs, 32 to 131072 rows and the following
validated (K, N) pairs.

| K | N |
| --- | --- |
| 5120 | 5120, 13824 |
| 13824 | 5120 |
| 5376 | 7168, 28672 |
| 7168, 14336 | 5376 |

Forward selects a tile by projection geometry and final wave occupancy.
The joint backward kernel assigns both dW and dX tiles to each CTA, with
more dX work on CTAs that have fewer dW tiles. Each tile has a single
owner. Other shapes or smaller CU budgets use dense NT or ATen `addmm_out`
with bias, and separate NN and TN products. Selected medium projections
also use dense NT. Reduction order can differ from PyTorch.

The wrapper can compute bias gradients within the joint launch or overlap
a reduction with the matrix gradients. The caller stream waits for that
reduction. Graph capture disables this overlap. Warm up the selected paths
before capture. Callers handle distributed synchronization.

## Replay

Set `PPU_LIB_SHOW_PARAMS=1` to record the projection, dimensions, dtype,
bias presence for forward and requested CU count. Replay generates fresh
inputs. Set `show_log=1` to inspect forward and backward dispatch. Tiled
launches report the primary tile, tail rows, grid and block sizes, and
shared memory in bytes. The dump does not preserve values, storage
offsets, autocast state or which inputs require gradients.

```bash
python tests/run_deep_gemm.py --require_supported \
  --format='Bf16Linear,data_type:bf16,m:320,n:13824,k:5120,with_bias:1'
python tests/run_deep_gemm.py --require_supported \
  --format='Bf16LinearBackward,data_type:bf16,m:513,n:7168,k:5376,num_sms:39'
```
