# EP8 MXFP4 decode on PPU0015

`deep_gemm.mega.ep8_decode.EP8Decode` is an experimental opt-in forward
for the following fixed routed-expert layouts. The existing MegaMoE API
is unchanged. The keyword-only `topk` selects the entire row of this table.

| Model | topk | Hidden H | Intermediate | Experts E | Experts per rank | SwiGLU limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM-5.3 | 8 (default) | 6144 | 2048 | 256 | 32 | None |
| DeepSeek-V4-Flash | 6 | 4096 | 2048 | 256 | 32 | 10 |
| Qwen3.8-Flash-Next | 10 | 2560 | 640 | 512 | 64 | None |

Use `EP8Decode.supports_layout(topk)` to check device and extension support.
Every rank must choose the same layout and capacity. Each rank owns a
contiguous expert range. Build the Python package and extension together.

## Choosing a graph

Use this path for replicated decode inputs. When input placement is unknown,
use a representative batch to select between two pre-captured graphs.
Call the helper on every rank with the same group. Select the standard
pipeline for independent, partially replicated or changing layouts.

```python
from deep_gemm.mega.ep8_decode import EP8Decode

graph = EP8Decode.select_graph(
    group, x, topk_ids, standard=standard_graph, replicated=replicated_graph
)
graph.replay()
```

This optional probe compares all input and ID bytes against the first rank.
It synchronizes across ranks and with the host once during selection. Do not
call it in the decode loop. A changed layout requires a new decision outside
capture. The probe is conservative and ignores source-specific weights.
The low-level plan always checks actual packets on device. If they differ,
the plan computes the rows separately, which can be slower than the standard
API. The plan does not switch collective sequences during replay.

## Usage

Select one device per rank and initialize a peer-accessible process group
before allocating the plan. Call the constructor on each rank with the
same capacity. Use 1–128 tokens per rank. For an idle rank, pass a masked
row and ignore its result. For other shapes use the standard MegaMoE API.

```python
import torch
import deep_gemm
from deep_gemm.mega.ep8_decode import EP8Decode

# Prepare these once, outside graph capture.
plan = EP8Decode(group, max_tokens=128, topk=8)
w1, w2 = deep_gemm.transform_weights_for_mega_moe(raw_gate_up, raw_down)
out = torch.empty_like(x)
plan(x, topk_ids, topk_weights, w1, w2, out)
```

- All input, output and transformed weight pointers must be 16-byte aligned.
  A contiguous view with a nonzero storage offset can violate this condition.
- Supply contiguous BF16 input and output of shape `[T,H]`, int64 IDs
  and FP32 weights of shape `[T,topk]`. Use distinct expert IDs in `[0,E)` per row.
  Top-6 and Top-10 also accept int32 IDs directly from the router.
  For these layouts pass unscaled FP32 weights and the optional keyword
  `routing_scale` (default 1.0) to fold the multiplication into dispatch.
  Top-8 expects pre-scaled weights and the default scale.
  Use -1 in masked slots. The caller is responsible for valid ID values.
- Prepare the two weight pairs exactly once from the same raw shapes and
  scale layout as the public W4A4 entry. Input quantization is part of the
  forward. No separate pre-dispatch call is needed.
- Keep the plan and all captured tensors alive through the last replay.
  Submit calls in the same order on every rank, serially on one stream.
  Replaying a graph uses the captured tensor addresses and row count.
  Copy fresh inputs into those tensors before the next replay.

## Execution

Dispatch packs each token in MXFP4 and sends one packet to each destination
that owns a selected expert. For a given destination and row, all eight
sources must agree on the slot mask, local expert IDs, packed activations
and scale bytes to share the computation. Otherwise that destination handles
each source separately. The decision is local to each destination.

The first expert GEMM fuses SwiGLU and requantization. The second returns
BF16 tiles to their source ranks. The respective M tile sizes are 16/32
for Top-8, 32/32 for Top-6 and 16/16 for Top-10. A shared tile
goes to all eight ranks. Each source applies its own routing weights, after
waiting for return tiles. Top-8 can reduce the first two slots early. Sharing saves expert computation. Dispatch and the
eight return destinations still cost time, especially for independent routes.

## Validation

Run on eight otherwise idle PPU0015 devices from the checkout after building
the host extension. The benchmark uses seeded synthetic weights and inputs.

```bash
torchrun --standalone --nproc-per-node=8 tests/test_ep8_decode.py \
    --rows 64 128 --rounds 5 --iters 100 --checked 4
```

Select `--model glm53` (default), `--model v4flash` or `--model qwen38`.
Omit `--rows` for the wider sweep. The test compares every output element
on every rank against the public implementation, both eagerly and after
graph replay. It checks selected rows against the distributed quantization-aware
reference with the repository's difference threshold. Cases include independent,
half-shared, shared and skewed traffic, plus changed IDs, scales, activations,
routing weights and masked slots. The skew case routes only to 12 experts on
rank zero and deliberately stresses imbalance.

The timing includes BF16 pre-dispatch through weighted reduction for both
paths. Each sample is the slowest rank's mean graph replay time over the
requested iteration count. The run alternates order and reports all samples
and the median in microseconds. Model loading, JIT compilation, routing,
attention and request scheduling are outside this measurement.

## Parameter recording and replay

Set `PPU_LIB_SHOW_PARAMS=1` to record BF16 token counts, capacity buckets and Top-K.
No activations, weights, routing values or peer addresses are recorded.
Replay uses seeded weights and all route patterns for the recorded shape.
Use the same record on all eight ranks. This replays uniform per-rank shapes.

```bash
torchrun --standalone --nproc-per-node=8 tests/run_deep_gemm.py \
  --format 'EP8Decode,data_type:bf16,tokens:33,bucket:64,topk:6' --require_supported
python tests/checkin/run_checkin.py --suite ZW-M890P-EP8Decode
```
