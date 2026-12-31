# PPU MegaGate API

`deep_gemm.bf16_mega_gate` fuses a BF16 gate GEMM, scoring and MoE top-k
routing on PPU1.0 (810E) and PPU1.5 (M890), using a single kernel by default
and an internal two-pass specialization for eligible M890 shapes.
It takes token features `x [T,H]` and router weights `weight [E,H]`,
accumulates `x @ weight.T` in FP32, and returns expert IDs and routing weights.

## Python signature

The parameter order and defaults match the
[pybind API](../../csrc/apis/mega_gate.hpp).

```python
def bf16_mega_gate(
    x, weight, num_topk,
    use_shared_as_routed, num_shared_experts,
    routed_scaling_factor, ep_rank,
    scoring_func="sqrtsoftplus",
    mask=None,
    bias=None,
    image_bias=None,
    image_token_mask=None,
    fix_routing_mask=None,
    to_physical_map=None,
    logical_count=None,
    unmapped_topk_idx=None,
    force_random=None,
    out=None,
    round_logits_to_bf16=False,
) -> tuple[torch.Tensor, torch.Tensor]: ...
```

The first seven arguments are required. Define `K = num_topk` and
`S = num_shared_experts` when `use_shared_as_routed=True`, otherwise `S = 0`.

| Argument | Shape / type | Meaning |
| --- | --- | --- |
| `x` | BF16 `[T,H]` | Token features |
| `weight` | BF16 `[E,H]` | Weights for all routed experts |
| `num_topk` | int | Number of routed experts selected per token |
| `use_shared_as_routed` | bool | Append shared experts to each token's output |
| `num_shared_experts` | int | Number of shared experts when enabled |
| `routed_scaling_factor` | finite float | Multiply normalized routed weights by this value |
| `ep_rank` | nonnegative int | Rank-dependent selection among physical expert replicas |
| `scoring_func` | str | `"sqrtsoftplus"` (default), `"sigmoid"`, or `"softmax"` |
| `mask` | bool `[T]` | False entries disable the corresponding token |
| `bias` | FP32 `[E]` | Expert bias used for ranking |
| `image_bias` | FP32 `[E]` | Ranking bias for image tokens |
| `image_token_mask` | bool `[T]` | Select `image_bias` for True entries |
| `fix_routing_mask` | bool `[T]` | Reuse logical expert IDs from `unmapped_topk_idx` |
| `to_physical_map` | INT32 `[E+S,D]` | Physical expert IDs, with capacity for D replicas per logical expert |
| `logical_count` | INT32 `[E+S]` | Valid replica count per logical expert |
| `unmapped_topk_idx` | INT64 `[T,K]` | Optional logical-ID output; also input for fixed routing |
| `force_random` | bool `[T]` | Generate random physical routing for True entries |
| `out` | tuple of tensors | Reuse `(INT64 [T,K+S], FP32 [T,K+S])` output buffers |
| `round_logits_to_bf16` | bool | Round logits to BF16 before routing. Defaults to `False`. Only `"softmax"` supports `True`. |

## Scoring and outputs

By default, routing uses FP32 logits. Set `round_logits_to_bf16=True` to emulate
a gate GEMM with BF16 output. MegaGate accumulates in FP32, sums any split-K
partials, then rounds each logit once to BF16 and converts it back to FP32.
Rounding can change expert selection and weights. Output types stay unchanged.

Normal routing uses the following steps, with one scoring function per call.

```text
logits = x.float() @ weight.float().T
if round_logits_to_bf16:
    logits = logits.bfloat16().float()
scores = sqrt(log(1 + exp(logits)))   # sqrtsoftplus
scores = sigmoid(logits)             # sigmoid
scores = softmax(logits, dim=-1)     # softmax
ranking = scores + selected_bias
logical_ids = topk(ranking, K)
selected_scores = gather(scores, logical_ids)
```

`selected_bias` is `image_bias` for image tokens, otherwise `bias`, or zero
when the corresponding bias is absent. Bias affects expert selection.
Routing weights use the selected unbiased scores.

For `sqrtsoftplus`, routed weights are
`selected_scores / (sum(selected_scores) + 1e-20) * routed_scaling_factor`.
For `sigmoid` and `softmax`, the denominator is the selected-score sum when
positive, otherwise 1, so an all-zero selection produces zero weights. Without
bias (`bias` and `image_token_mask` both absent), `softmax` selects top-K
directly on the optionally rounded logits and normalizes over the selected K
logits. This avoids ties from underflow in a full-row softmax. When `bias` or
`image_token_mask` is supplied, MegaGate computes full-row FP32 softmax before
adding bias and ranking.
Normal ranking breaks equal scores plus bias by the smaller logical expert ID.

The return value is `(topk_idx, topk_weights)`, with INT64 and FP32 tensors
of shape `[T,K+S]`. Without a physical map, IDs are logical expert IDs.
With a physical map, IDs come from `to_physical_map`; optional
`unmapped_topk_idx` receives the selected logical IDs before mapping.

Shared experts occupy the final S slots, use logical IDs `E .. E+S-1`
before mapping, and have weight 1.0. Normal routed weights use the first K slots.

Masked tokens produce IDs `-1` and weights `0`, including shared slots;
their `unmapped_topk_idx` entries are also `-1`.
For active tokens, `force_random` takes precedence over `fix_routing_mask`.
Random routing emits distinct physical IDs and random weights in `(0,1]`;
logical-ID output is `-1`.
Fixed routing reads the first K logical IDs from `unmapped_topk_idx`,
preserves their slot order, and computes their weights using the selected
scoring function before applying physical mapping. For `softmax`, fixed routing
always applies K-way softmax to the selected logits after optional rounding,
even when `bias` is supplied. Weights remain normalized and do not underflow to zero
when an unselected expert has a much larger logit.

## Layout and value requirements

- All tensors reside on the same PPU device as `x`. Inputs, metadata and
  `out` tensors are contiguous. `unmapped_topk_idx` also accepts padded
  rows with unit column stride.
- `x` and `weight` data pointers are 16-byte aligned.
- `0 <= T <= 2**20`; `H > 0` and `H % 256 == 0`.
- `0 < E <= 1024` and `E % 4 == 0`; `1 <= K <= E` and `K+S <= 32`.
- When shared routing is enabled, `S` is 1 or 2, `K % S == 0`, and
  `E % (K // S) == 0`.
- Supply `image_bias` and `image_token_mask` together.
- Supply `to_physical_map` and `logical_count` together. Each count is in
  `[1,D]`; the first `logical_count[e]` map entries hold valid physical IDs
  for expert e. Shared expert entries are included when S is positive.
- Fixed routing requires a populated `unmapped_topk_idx`. For active fixed
  tokens, provide K distinct routed logical IDs in `[0,E)`.
- A zero-token call returns empty outputs of shape `[0,K+S]`.

## Execution path and workspace

By default, `bf16_mega_gate` launches a single fused kernel
(`ppu0010_bf16_mega_gate`) on both PPU1.0 (810E) and PPU1.5 (M890).

On PPU1.5 (M890), when the full physical CU budget is active
(`get_num_sms() == multiProcessorCount >= 36`) and deterministic mode is
disabled (`use_deterministic_algorithms(False)`), eligible non-shared shapes
(`448 <= T <= 1024`, `1 <= K <= 16`, `H % 128 == 0`, `S == 0`, without
`image_token_mask` or `fix_routing_mask`) automatically
dispatch a non-cooperative two-pass specialization
(`ppu0015_bf16_mega_gate_p1` followed by `ppu0015_bf16_mega_gate_p2`):

- `sqrtsoftplus` with `bias`: `E == 384`, `H >= 4096`.
- `sigmoid`: `E == 256`, `H >= 7168`, `480 <= T <= 512`; or `E == 384`,
  `H >= 7168`, `T >= 768`; or `E == 384`, `H >= 5120`, `T > 768`.
- `softmax` (with or without `bias` and `round_logits_to_bf16`): `E == 768`,
  `H >= 7168`.

All eligible two-pass windows above also support per-token `force_random`.
Pass 1 still executes the gate projection unchanged (preserving launch topology
for CUDA Graph replay across dynamic `mask` and `force_random` updates). Pass 2
checks padding (`mask`) first, then for active `force_random=True` rows samples
physical expert IDs and weights using the same RNG and physical-slot selection
as the single-kernel path without reducing logits or performing finite-logit
checks on those rows; all other active rows continue through normal scoring.

The two-pass path preserves the API and output semantics above and allocates a
transient FP32 partial-sum buffer of shape `[T * split_k * E]` on the active
stream via PyTorch's caching allocator (released when the call returns;
CUDA Graph capture records the private-pool allocation and replays safely with
updated inputs). Restricted CU budgets (`get_num_sms() < multiProcessorCount`)
and `use_deterministic_algorithms(True)` always fall back to the single-kernel
path.

## Example

```python
import torch
import deep_gemm

T, H, E, K = 128, 5120, 384, 6
x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
weight = torch.randn(E, H, device="cuda", dtype=torch.bfloat16) * H**-0.5
bias = torch.zeros(E, device="cuda", dtype=torch.float32)

topk_ids, topk_weights = deep_gemm.bf16_mega_gate(
    x, weight, K,
    use_shared_as_routed=False,
    num_shared_experts=1,
    routed_scaling_factor=1.5,
    ep_rank=0,
    bias=bias,
)
assert topk_ids.shape == topk_weights.shape == (T, K)
assert topk_ids.dtype == torch.int64
assert topk_weights.dtype == torch.float32

# Select sigmoid scoring with the same inputs and output layout.
sigmoid_ids, sigmoid_weights = deep_gemm.bf16_mega_gate(
    x, weight, K,
    use_shared_as_routed=False,
    num_shared_experts=1,
    routed_scaling_factor=1.5,
    ep_rank=0,
    scoring_func="sigmoid",
    bias=bias,
)
```

For the DSpark draft model, use `E=128`, `H=5120`, and `K=3`.

See [MegaGate tests](../../tests/test_mega_gate.py) for routing controls and
[the check-in lists](../../tests/checkin/) for representative correctness cases.
