# MegaHC for Qwen on M890

`deep_gemm.mega_hc` prepares the next attention or MoE block in Qwen models
with four gated residual branches. It supports BF16 inference with H = 2048
or 2560, rank R = H / 8 and 0–32768 rows M per rank. It has no autograd
registration. For DeepSeek Sinkhorn mixing, use `deep_gemm.mega_mhc`.

## Example

```python
import torch
import deep_gemm

# Pack once per layer before graph capture.
weights = deep_gemm.pack_mega_hc_weights(norm_weight, down_weight, gate_weight, up_weight)
new_residual = torch.empty_like(residual)
new_normed = torch.empty_like(residual)
new_gate = torch.empty_like(gate)
y_bf16 = torch.empty_like(x)
deep_gemm.mega_hc(x, residual, gate, weights, new_residual, new_normed, new_gate, y_bf16,
                  rmsnorm_eps=1e-6)
```

Feed `y_bf16` to the next block. Pass that block's output as `x` together with
`new_residual` and `new_gate` to the next HC call. For the first call supply
`2 * sigmoid(old_normed.float().reshape(M, 4*H) @ old_inject_weight.float().T / 4)` in FP32.

## Inputs and outputs

```python
def pack_mega_hc_weights(norm_weight, down_weight, gate_weight, up_weight, *, out=None): ...
def mega_hc(x, residual, gate, weights, new_residual, new_normed, new_gate, y_bf16, *, rmsnorm_eps=1e-6) -> None: ...
```

Use contiguous, 16-byte aligned tensors on the current PPU. The four outputs
must be disjoint from each other and all inputs. `mega_hc` writes them in place
and returns `None`. M = 0 validates the arguments without launching a kernel.
The keyword-only `rmsnorm_eps` defaults to 1e-6 and must be finite and positive.

| Tensor | Shape | Dtype |
| --- | --- | --- |
| `norm_weight` (offset from one) | [4H] | BF16 |
| `down_weight` | [R, 4H] | BF16 |
| `gate_weight` (next injection) | [4, 4H] | BF16 |
| `up_weight` | [4H, R] | BF16 |
| `x`, `y_bf16` | [M, H] | BF16 |
| `residual`, `new_residual`, `new_normed` | [M, 4, H] or [M, 4H], same layout | BF16 |
| `gate`, `new_gate` | [M, 4] | FP32 |

## Weight lifetime

Pack on CPU or the current PPU. Keep all four packed tensors on the execution
device. They own a norm copy, a padded Down/Gate projection and two Up layouts.
Split concatenated Down/Gate weights at row R before packing.

To refresh captured weights, wait for earlier uses to finish, then call
`deep_gemm.pack_mega_hc_weights(norm_weight, down_weight, gate_weight, up_weight, out=weights)`.
The four destinations must be disjoint from each other and the sources.
Refresh inference-mode tensors in inference mode.

## Numerical contract

For each branch, the operator rounds `residual + gate * x` to BF16, then
applies RMSNorm over H with scale `1 + norm_weight` and saves BF16 `new_normed`.
With `z = new_normed.reshape(M, 4*H)`, the remaining computation is

```python
down = (z.float() @ down_weight.float().T).bfloat16()
act = torch.nn.functional.silu(down.float() / 4).bfloat16()
mix = torch.sigmoid(act.float() @ up_weight.float().T)
y_bf16 = (mix * z.float()).view(M, 4, H).mean(1).bfloat16()
new_gate = 2 * torch.sigmoid((z.float() @ gate_weight.float().T) / 4)
```

Decode and prefill accumulate in FP32 and use FP32 Up and injection logits
before sigmoid. Fixed-order split reductions can differ from a separate
GEMM with a different accumulation order.

## Dispatch and graph lifetime

Eager execution, compile-only mode and graph capture share the same static
schedule. `show_log=1` prints the selected plan. With all 39 SMs, cooperative
decode covers M=1–64 at H=2048 and M=1–128 at H=2560. Larger batches use
staged kernels that can overlap Norm and Down. With a reduced SM budget,
M=0 and M=65–32768 are supported. M=1–64 requires all 39 SMs.

MegaHC requires HGCC for its kernel scheduling options. Set
`DG_JIT_USE_HGRTC=0` (the default) before calling `mega_hc`.
Warm up each shape before capture and keep all inputs, packed weights and
outputs alive for replay. Within a capture, serial decode calls on the same
stream share counters for each hidden size and split count. The graph resets
each set once per replay. Separate captures and eager calls use independent
counters. The graph owns its counters until the graph and its executable
are destroyed and outstanding replays finish. Release is asynchronous and
requires no further calls on the capture stream. Serialize replays
that share buffers.

## Validation and replay

```bash
python tests/test_mega_hc.py
python tests/test_mega_hc.py --tokens 24 --hidden 2560 --benchmark
PPU_LIB_SHOW_PARAMS=1 python tests/test_mega_hc.py --tokens 129 --hidden 2048
python tests/run_deep_gemm.py --format 'MegaHC,data_type:bf16,case:pack,hidden:2048'
python tests/run_deep_gemm.py --format 'MegaHC,data_type:bf16,m:129,hidden:2048,flat:0,rmsnorm_eps:1e-5,num_sms:39'
```

Replay generates fresh tensors. Use `flat:1` for two-dimensional residuals.
The benchmark times graph replay only. Tests check all four outputs against
PyTorch with relative L2 below 0.002 and `calc_diff` below 5e-5.
