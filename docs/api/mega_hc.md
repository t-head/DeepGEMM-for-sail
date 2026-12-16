# MegaHC on M890

`deep_gemm.mega_hc` fuses a four-branch residual update, per-branch RMSNorm,
low-rank Down and gate projections, SiLU, and the Up projection with sigmoid
mixing. The RMSNorm epsilon is 1e-6. This is an inference operator for
H = 2048 or 2560, rank R = H / 8, and 0 to 32768 local rows M.
The cooperative decode path (1 to 64 rows) requires 39 SMs and a grid of
117 resident CTAs. M = 0 is a no-op.

## Example

```python
import torch
import deep_gemm

# Pack once per layer after loading frozen BF16 weights.
weights = deep_gemm.pack_mega_hc_weights(
    norm_weight=norm_weight, down_weight=down_weight,
    gate_weight=gate_weight, up_weight=up_weight,
)

# Allocate one set of outputs per in-flight invocation.
updated = torch.empty_like(residual)
normed = torch.empty_like(residual)
y = torch.empty_like(x)
next_gate = torch.empty_like(gate)
deep_gemm.mega_hc(
    x=x, residual=residual, gate=gate, weights=weights,
    updated=updated, normed=normed, y=y, next_gate=next_gate,
)
```

## Tensors

Use contiguous, 16-byte aligned tensors on one device. The function writes
the four supplied outputs and returns `None`. Outputs must be disjoint from
one another and from inputs.

| Name | Shape | Dtype |
| --- | --- | --- |
| norm_weight (offset from one) | [4H] | BF16 |
| down_weight | [R, 4H] | BF16 |
| gate_weight | [4, 4H] | BF16 |
| up_weight | [4H, R] | BF16 |
| x, y | [M, H] | BF16 |
| residual, updated, normed | [M, 4, H] or [M, 4H], same layout | BF16 |
| gate, next_gate | [M, 4] | FP32 |

Keep the packed tuple intact. It retains the norm weight, combines Down and
gate with 12 padding rows, and stores both decode and prefill Up layouts.
Repack after changing any weights.

## Dispatch and testing

The first eager call compiles and times candidates on the caller's stream
and caches the plan by device, M and H. Warm up the intended shapes before
graph capture. A cold capture uses the first legal candidate without tuning.
Decode counters are stream-local. Serialize graph replays sharing the same
capture stream.

Prefill can run Norm and Down on separate streams. For H=2560 the tuner
compares normalizing one or two branches per CTA. For H=2048 it compares
balanced Down grids over two or three waves, including shorter first and
last chunks to reduce the time spent outside the overlap.

For full Up tiles with enough Split-K choices, a cost estimate ranks splits
within each Down tile by wave count, K steps and FP32 reduction traffic.
The tuner times the two lowest-cost splits and nearby alternatives.
It keeps all choices for partial Up tiles. Up + Mix uses 128 rows per tile
for up to 128 rows. Larger inputs can use 128 or 256 rows per tile,
including a partial final tile.
Set `show_log=1` to print the plan selected on the first eager call.

Run from the repository root with the newly built package on the Python path.

```bash
python tests/test_mega_hc.py
python tests/test_mega_hc.py --tokens 8 --hidden 2560 --benchmark
python tests/test_mega_hc.py --tokens 32768 --hidden 2048 --benchmark
```

The benchmark times the complete graph replay, excluding packing, JIT
compilation, tuning and output allocation.
