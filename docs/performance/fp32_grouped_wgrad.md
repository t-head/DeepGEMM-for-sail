# FP32 accumulation into per-expert gradients on M890

`k_grouped_bf16_gemm_tn_nopad` accepts an optional keyword-only
`d_ptrs` for the Megatron layout with separately owned expert gradients:

```python
d_ptrs = torch.tensor(
    [grad.data_ptr() for grad in main_grads],
    dtype=torch.int64,
    device=dy.device,
)
shape = (len(main_grads), dy.shape[1], x.shape[1])
descriptor = main_grads[0].expand(shape)
deep_gemm.k_grouped_bf16_gemm_tn_nopad(dy, x, descriptor, expert_ends, d_ptrs=d_ptrs)
```

Supply one address for each expert. Each address must refer to a disjoint,
128-byte-aligned row-major FP32 allocation of shape `[M, N]` on the same device
as the inputs. Keep the table and its allocations alive through the last use,
including graph replays. Refresh the table when the allocations change. The
extension checks table metadata on the host. The caller owns validation of
the addresses stored in the table. Pass `c=None` and supply M and N in multiples
of 64. The descriptor supplies shape and dtype. Each nonempty expert adds the
current microbatch's FP32 gradient into its existing buffer. Empty expert
buffers retain their previous values.

The compact kernel reuses its BF16 operand pipeline. The FP32 specialization
uses the completed operand shared-memory stages to preload old gradients with
AIU. Adjacent lanes exchange accumulator values to form aligned FP32 vector
stores. It drains the last reduction stage before reusing shared memory. The
established packed FP32 and BF16 overwrite call forms remain available.

The SDK 2.1.3 Session 106 source was rebuilt against SDK 2.2 for the reference
comparison. The original binary requires `libhgrtc.so.1.0`. The replay starts
from nonzero FP32 gradients and makes two accumulation calls before checking
the output. The GPU tests also check exact preservation of empty expert
gradients, guard elements, and changing expert ends under graph replay.

## SDK 2.2 validation

All 15 focused tests passed on one idle 39-CU M890P. The benchmark compares
the port with the existing T-Head FP32 kernel from `5d6bf81`. The packed
baseline accumulates with aliased C and D. The copy baseline also batches
copies into and out of that layout at each microbatch. The release build on
this host uses the same vendor Torch host compatibility used for the original
FP32 comparison. R736 operands were reconstructed from the saved training
capture. The Qwen iteration-8 cases replay captured projection operands for
32 local experts. FC1 is the fused gate/up projection with weight shape
`[out=1280, in=2560]`. FC2 is the down-projection with weight shape
`[out=2560, in=640]`.

Values are useful TFLOP/s. Timings are projection wgrad only, including
the copies shown in that column.

| Capture | Projection | Routes | T-Head packed | T-Head + copies | Port direct | Port / packed | Port / copies |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r736-rank00 | fc1 | 127,035 | 324.3 | 303.5 | 341.0 | 1.05× | 1.12× |
| r736-rank00 | fc2 | 127,035 | 285.1 | 263.6 | 281.6 | 0.99× | 1.07× |
| r736-rank16 | fc1 | 128,991 | 332.6 | 308.6 | 336.8 | 1.01× | 1.09× |
| r736-rank16 | fc2 | 128,991 | 314.6 | 289.0 | 308.9 | 0.98× | 1.07× |
| Qwen rank 0 | fc1 | 121,532 | 281.8 | 216.0 | 289.6 | 1.03× | 1.34× |
| Qwen rank 0 | fc2 | 121,532 | 150.5 | 127.7 | 198.9 | 1.32× | 1.56× |
| Qwen rank 16 | fc1 | 92,658 | 229.2 | 173.1 | 230.4 | 1.00× | 1.33× |
| Qwen rank 16 | fc2 | 92,658 | 133.9 | 114.3 | 169.8 | 1.27× | 1.49× |

Maximum sampled relative L2 error after two updates: 4.48e-07.

## Packed FP32 accumulation

The packed fast path accepts the existing `c=d` call. It selects a
256×128×32 tile with four stages and two CTA slots per CU for tall,
128-column-aligned projections with a 128-column remainder at the
256-column boundary. Selection requires M divisible by 256, N in
[640, 1152] with N mod 256 = 128, M at least 3N, at least 16 groups,
a nominal operand capacity of at least 2,048 rows per group, and a
128-byte-aligned destination. The capacity is host-visible. The GPU
prefix sums still determine each expert's actual rows.

The synthetic screen covered N=512, 640, 896, 1152, and 1408. Balanced
and skewed cases within the selection region benefited. A balanced
N=1408 case and the aligned N=512 controls were slower with the candidate
tile, which established the need for the upper width bound and 128-column
remainder. The packed variant and the per-expert pointer table share the
AIU preload and FP32 vector-store epilogue.
