# DeepSeek V4.1-Flash QKV LoRA projection on M890

## Python API

```python
deep_gemm.experimental.v41f_qkv_lora(
    x, qkv_weight, q_b_weight, q_norm_weight, kv_norm_weight,
    positions, cos_sin, slots, q, cache, eps,
)
```

The operator consumes FP8 activations and QKV projection weights, runs QKV-A
and Q-B with the intervening row operations, and writes BF16 Q and SWA KV
into the caller's `q` and `cache`. It returns `None` and uses the current stream
on the current M890 device. The
[experimental API registry](../../csrc/apis/experimental.hpp) binds the
C++ entry point `deep_gemm::experimental::v41f_qkv_lora`.

## Arguments

`M` is the token count from `x` and must be in `[1, INT32_MAX]`. `N` is the
number of rows in `q_b_weight` and must be 32,768 or 36,864. Each FP8 argument
is a `(values, scales)` pair. Dequantization multiplies each FP8 value by its
FP32 scale.

| Argument | Values | Scales | Meaning |
| --- | --- | --- | --- |
| `x` | FP8 E4M3FN `[M, 5120]` | FP32 `[M, 1]` | Activation with one scale per token. |
| `qkv_weight` | FP8 E4M3FN `[1792, 5120]` | FP32 `[1792, 1]` | Q-A's 1,280 rows followed by SWA KV's 512 rows, with one scale per output channel. |
| `q_b_weight` | FP8 E4M3FN `[N, 1280]` | FP32 `[N, 1]` | Main Q occupies the first 32,768 rows, followed by 4,096 optional indexer rows. One scale per output channel. |
| `q_norm_weight` | BF16 `[1280]` | | Original Q-A RMSNorm weight. The operator doubles it internally. |
| `kv_norm_weight` | BF16 `[512]` | | SWA KV RMSNorm weight, applied at its supplied magnitude. |
| `positions` | INT32 `[M]` | | One index into `cos_sin` per token with a valid cache slot. |
| `cos_sin` | FP32 `[P, 64]`, with `P > 0` | | First 32 columns are cosines, last 32 are sines. RoPE pairs are interleaved. |
| `slots` | INT32 `[M]` | | Flattened physical cache slots. Negative indices and indices at or above capacity skip cache insertion. |
| `q` | BF16 `[M, N]` | | Caller-owned output. Columns follow the Q-B weight rows. Every token produces Q, including tokens that skip cache insertion. |
| `cache` | UINT8 `[pages, slots_per_page, 1, 528]` | | Caller-owned SWA cache. Each slot has 512 E4M3FN payload bytes followed by 16 UE8M0 scale bytes, one scale per 32 values. |
| `eps` | Finite positive float | | Shared RMSNorm epsilon. |

All tensors must be on the current device. The FP8 pairs, norm weights,
and Q buffer must be contiguous and 16-byte aligned. `positions`, `slots`,
and `cos_sin` must be contiguous and 4-byte aligned.

Cache dimensions `pages` and `slots_per_page` must be positive. The slot
stride is 528 bytes, the byte stride is 1, and the page stride must be at
least `slots_per_page * 528` bytes. The cache address and page stride must
both be 4-byte aligned. For tokens that write to the cache, supply distinct
slot indices and positions in `[0, P)`. The operator leaves untouched slots
and page padding intact.

### Supported value range

Choose `x`, `qkv_weight`, and their scales so that the BF16 QKV-A projection
produces finite values for every Q-A row and every KV row selected for cache
insertion. For each of those rows, the RMSNorm sum of squares must remain
finite in FP32 before division by the row width.

Host-side tensor validation covers metadata only. The caller must ensure these
value constraints hold on every execution, including Graph replay after
in-place updates.

## Computation

| Projection | GEMM type | Groups | M | N | K |
| --- | --- | --- | --- | --- | --- |
| QKV-A | Dense GEMM | 1 | `M` | 1792 | 5120 |
| Q-B | Dense GEMM | 1 | `M` | `N` | 1280 |

QKV-A rounds its output to BF16 and splits it into Q-A and KV. The Q-A branch
applies RMSNorm with twice the supplied weight and quantizes each row to E4M3FN
with FP32 scale `max(amax(abs(normalized_q_a)), 1e-4) / 448`. Q-B consumes
that FP8 pair and writes BF16 Q. The KV branch applies RMSNorm to the full
row, applies RoPE to its last 64 dimensions, and quantizes and writes each
valid cache slot. Q RoPE remains in the downstream attention flow.

For `M <= 128`, row processing rounds RMSNorm and KV RoPE outputs to BF16
before the next operation. For `M > 128`, it keeps those values in FP32 until
FP8 quantization. The two paths can yield different FP8 values and scales.

## Upstream compatibility

The [upstream DeepGEMM API at revision `09e7d8e`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/experimental/v41f_qkv_lora.hpp)
uses the same argument order, Q widths, and caller-owned outputs.

Upstream uses MXFP8 GEMM operands with one UE8M0 scale per 32 K elements.
For an operand of shape `[R, K]`, its aligned column-major `[R, K / 128]`
scale tensor packs four exponents into each INT32 element. The M890
projection path uses E4M3FN with FP32 scales per activation token or weight
output channel. Callers moving from upstream need to prepare operands in
the FP32 scale layout. The SWA cache retains its packed UE8M0 format, which
is shared with the attention reader.

## Uniform FP8 SWA variant

`deep_gemm.experimental.v41f_qkv_lora_uniform_fp8` takes the same projection
arguments, but uses an E4M3FN cache view of shape
`[pages, slots_per_page, 1, 512]` with a 512-byte slot stride. KV is normalized
and rotated in FP32, rounded to BF16, and converted to E4M3FN at scale 1. No
scale bytes are written. This variant uses the supplied Q-A RMSNorm weight
without doubling it, and rounds the normalized Q-A to BF16 before quantization.

Set `skip_slot_zero=True` for a pool with a reserved dummy slot 0; negative
and out-of-capacity locations also skip writes. The Q output is unchanged by
which slots are written. Use this variant only with an attention reader
configured for uniform FP8.

## Caller integration

Select Mega-mHC's FP8 output `(y_fp8, y_token_sf)`. For the 64 main Q heads,
reorder the Q-B weight rows and their scale rows together from
`[64, 32, 16]` to `[32, 64, 16]`. For original head `h` and dimension `d`,
the destination row is `(d // 16) * (64 * 16) + h * 16 + (d % 16)`.
MegaAttention consumes this order directly. If indexer Q is needed, append
its 4,096 weight and scale rows in original head order. The indexer reads
columns `32768:36864`. The main and indexer column views both retain a row
stride of `N` elements.

DeepInfer's decode helper passes the FP8 pair, physical SWA slots, and a
preallocated Q buffer. Layers that fuse the local indexer projection use
36,864 columns. Layers with only main Q and DFlash drafts use 32,768
columns. The indexer still owns its Q RoPE and quantization, its K cache,
and candidate scoring and selection.
[DeepInfer projection helper at `7008148`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L108-L154),
[DFlash draft call](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L1060-L1123).

### Stream and Graph replay

Keep inputs and outputs live until work on the stream finishes. For Graph
capture and replay, keep addresses, shapes, strides, and scalar arguments
fixed. Tensor values and slot metadata can be updated in place between
replays. Concurrent calls use private intermediates. Coordinate writes to
shared output regions.

## M890 implementation

The host selects a plan using `M`, `N`, and available compute resources.
Both projections use the same QKV-specific CUTE kernel with an explicit
AIU pipeline, K traversal, and BF16 writeback. Both RMSNorms use FP32 FMA
and warp reduction for the square sum and `ppu.rsqrt.approx.f32` for the
reciprocal square root.

The FP32 Q-A path folds the row-wide inverse RMS and the Q-A weight multiplier
into the FP8 quantization factor. If the unnormalized weighted row overflows,
it applies the inverse RMS before multiplying by the weights.

The three-kernel path launches QKV-A, row processing, and Q-B separately.
With cooperative launch and 39 configured tensor CUs, both plans fuse
QKV-A and row processing into one kernel for `129 <= M <= 320` or
`385 <= M <= 511`. Compiled occupancy sizes the cooperative grid.
The two GEMMs specialize their N and K at compilation.
At `M=192, N=32768` on 39 configured tensor CUs, the tuned Q-B tile uses
a 48-by-64 warp tile and three pipeline stages.
At `M=224` on 39 configured tensor CUs, the default Q-B plan uses the
224-row tile selected by the general heuristic for either supported N.

On the 512-byte uniform-FP8 cache path, call
`experimental.v41f_qkv_lora_uniform_fp8_packet_q_b` with the same arguments
when the 32,768 Q-B weight rows and scales were prepared with
`prepare_q_b_packet_weights`. It uses the packet Q-B GEMM to write BF16
queries directly in MegaAttention's projected order. No output reindexing is
needed. For a combined projection, append 4,096 **unpermuted** indexer rows
and scales to the prepared main weights and pass a separate, contiguous
BF16 `index_q[M,4096]` output. The same GEMM writes the indexer columns in
their original order without an intermediate copy. The two output buffers
must not overlap. The QKV-A projection, row processing, and 512-byte SWA store are
identical to `v41f_qkv_lora_uniform_fp8`. Pass ordinary projected-order
weights to the original uniform-FP8 entry point.

For **projected-order weights** at `M=256, N=36864`, the regular
`experimental.v41f_qkv_lora_uniform_fp8` entry point also accepts
`index_q=` with a contiguous BF16 `[256,4096]` buffer. Supply a separate
contiguous BF16 `q[256,32768]`; the two outputs must not overlap.
Each Q-B tile writes directly to its destination, without a slice copy.
Omit `index_q` for the original combined output. Do not pass packet-permuted
weights to this entry point. The two layouts are not interchangeable.

For a native FP8 attention reader, supply a contiguous E4M3FN `q[M,32768]`
buffer to either uniform-FP8 variant, with the matching weight order.
Q-B applies interleaved RoPE and writes
unit-scale E4M3FN directly in MegaAttention's projected order. This mode preserves
BF16 rounding before and after RoPE. Every Q row reads the supplied position,
so all `positions` must index `cos_sin`, including rows whose cache writes
are skipped. The optional `index_q` stays BF16 and unrotated; the uniform
512-byte KV writes and slot masking are unchanged.

For projected weights at N=36864, both dense outputs can share one allocation.
Main Q starts at byte 0 with a 32768-byte row stride; Indexer Q starts at
byte `M * 32768` with an 8192-byte row stride. Both pointers must be 16-byte
aligned. No packet permutation, output copy or per-row padding is needed.

```python
storage = torch.empty(m * (32768 + 8192), device=x[0].device, dtype=torch.uint8)
q = storage[:m * 32768].view(torch.float8_e4m3fn).view(m, 32768)
index_q = storage[m * 32768:].view(torch.bfloat16).view(m, 4096)
deep_gemm.experimental.v41f_qkv_lora_uniform_fp8(
    x, qkv_weight, q_b_weight, q_norm_weight, kv_norm_weight,
    positions, cos_sin, slots, q, cache, eps, index_q=index_q,
)
attention_q = q.view(m, 32, 64, 16)
indexer_q = index_q.view(m, 32, 128)
```

For N=32768, allocate only Main Q and omit `index_q`. Never omit the Indexer
view for N=36864 when Main Q is FP8.

Choose the weight layout before capture. For BF16 combined projections,
prefer projected views when the consumers accept the row stride, or the
projected split at M=256 for dense outputs. The combined BF16 packet API
is for callers that already hold packet weights, not a reason to repack.

The single-tile Q8 scheduler derives the split from the active worker grid.
For 128 column tiles, let `r = 128 % workers`. If a full wave precedes the
tail and `0 < 2 * r <= workers`, each remaining column has two workers.
The scheduler rotates columns by the number of unsplit tiles so prefetch
and execution agree on columns `0..r-1`. Otherwise the single-tile path
uses the regular mainloop without split-tail prefetch. With 39 workers,
11 columns use 22 workers. With 36 workers, the 20 remaining columns
stay whole. Packet and vector RoPE still require the appropriate layout
and alignment.

Set `DG_V41F_QKV_LORA_GENERAL=1` to disable tuned tile overrides and dense
shape-to-tile lookup tables. For Q-B above 128 tokens, the general heuristic
uses a single M tile where weight loads dominate. At larger M it ranks tiles
by padded tensor work and repeated weight traffic, then uses output-width
alignment and tile parallelism to choose the geometry. These tiles prefetch
the next tile and combine scaling with writeback.

## Logging and UT replay

Set `show_log=1` to print the selected path, tiles, stages, and launch
resources. Set `PPU_LIB_SHOW_PARAMS=1` to emit one full-operator
`V41fQkvLora` record per call. Pass the value after `--format=` to
`tests/run_deep_gemm.py`.

```sh
python tests/run_deep_gemm.py --format \
  'V41fQkvLora,data_type:fp8,m:129,n:36864,cos_rows:4096,cache_pages:10,slots_per_page:17,page_stride_bytes:8988,eps:1e-5'
```

UT replay allocates outputs and synthesizes operands and slot metadata from
the record. It checks Q and the cache against numerical references by
default. Pass `--disable_acc` to run without reference comparisons.
`--benchmark` reports average GPU-event latency in microseconds per full
operator call after warmup. The dump includes `data_type`, `m`, `n`,
`cos_rows`, `cache_pages`, `slots_per_page`, `page_stride_bytes`, and `eps`.
Pass a dumped record as-is to reproduce its shapes, cache layout, and
epsilon. Handwritten cases can specify these inputs or use the replay
defaults. Tensor contents, slot mapping, stream identity, and Graph state
are outside the record's scope.

The replay device selects its own plan. Both Q widths and the three-kernel
path can be replayed on M890. Use a cooperative M890 with 39 configured
tensor CUs and an M in the intervals above to replay the two-kernel path.
Uniform FP8 records include `cache_slot_bytes:512` and `skip_slot_zero`; a record
without these fields uses the original 528-byte layout.
`projected_split:1` selects the regular split store. `packet_q_b:1`
selects packet weights. Both layouts accept `native_q8:1` for rotated
E4M3FN output. With projected weights and native Q8, set `projected_split:1`
only for N=36864. For the projected split benchmark, compare with
the Indexer copy only when a consumer requires dense rows. The views
baseline already suffices for a stride-aware consumer.
The [operator tests](../../tests/test_v41f_qkv_lora.py) cover the general
plan, Graph replay, a custom cache layout and epsilon, Mega-mHC integration,
and the FP32 overflow fallback.
