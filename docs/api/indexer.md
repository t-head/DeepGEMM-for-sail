# PPU indexer API

The weighted and AVG policies are intentionally separate. Ordinary FP8 stays on
legacy entry points; `fp8_fp4_*` weighted entry points support MXFP4 only on
PPU1.5 (M890). INT8 indexer entry points support only PPU1.0 (810E);
M890 rejects both non-paged and paged INT8 indexer calls. FP8 and MXFP4
compute calls are rejected on 810E before kernel dispatch, including AVG
and sparse. Sparse metadata generation is shared by 810E INT8 and M890
MXFP4; both pass `torch.int8` as the metadata dtype hint.
The weighted MXFP4 entry points do not silently quantize FP8 inputs.

| Family | Weights | Logits | Paged next_n |
| --- | --- | --- | --- |
| Legacy FP8 | FP32 | FP32 | 1 |
| Legacy INT8 (810E only) | FP32 or BF16 | Same dtype as weights | 1 |
| MXFP4 weighted | BF16 | BF16 | 1 |
| Sparse INT8 / MXFP4 | BF16 | Fixed BF16 | 1 (flatten multiple Q per request) |
| FP8 AVG | none | BF16 by default; optional FP32 | 1–6 |
| FP4 AVG | none | Fixed BF16 | 1–6 |
| Paged MoBA (M890) | none | FP32 or selected block IDs and positions | single span or ragged batch |
| INT8 AVG (810E only) | none; explicit Q quantization scales | Fixed BF16 | 1–6 |

Dense FP8 on M890 and dense INT8 on 810E support logical head dimensions
64 and 128. Sparse INT8 requires logical D128.
Logical D32 is unsupported and rejected by the non-paged/paged compute
entries and explicit paged metadata configuration, including FP8 AVG.
MXFP4 DSA, AVG and sparse remain restricted to logical D128 (packed D64).
Paged MoBA uses logical D256 and pools 32 BF16 heads before scoring.

Legacy `clean_logits` parameters default to False and reject True.
All AVG APIs omit `clean_logits`; nonpaged AVG requires `max_seqlen_k > 0`.
New weighted MXFP4 APIs have no `clean_logits` or `logits_dtype` parameter.
For DSA, AVG and sparse, logits outside the per-query valid window are unspecified. Mask or supply
valid lengths to top-k. The library does not call DeepSelect internally.

## Supported head dimensions and head counts

All D values below are **logical `head_dim`**. Dense weighted FP8/INT8 accept only D64 or
D128; INT8 AVG and sparse INT8 require D128. MXFP4 accepts only D128, represented by a
packed tensor dimension of 64. All other head dimensions are unsupported and rejected by host checks.
`num_heads` refers to Q heads, not the single KV head in a paged cache.

| API | Format / device | Logical head_dim | num_heads |
| --- | --- | --- | --- |
| `get_mqa_logits_metadata` | Compatibility stub | Not inspected | Ignored |
| `fp8_mqa_logits` | FP8 / M890 | 64, 128 | 8, 32, 64 |
| `int8_mqa_logits` | INT8 / 810E only | 64, 128 | 32, 64 |
| `fp8_fp4_mqa_logits` | MXFP4 / M890 | 128 | 32, 64 |
| `get_paged_mqa_logits_metadata` | FP8 / M890 | 64, 128 | DSA: 8, 32, 64; AVG: 4 |
| `get_paged_mqa_logits_metadata` | MXFP4 / M890 | 128 | DSA: 32, 64; AVG: 4, 8 |
| `get_paged_mqa_logits_metadata` | INT8 / 810E | DSA: 64, 128; AVG: 128 | DSA: 32, 64; AVG: 4, 8 |
| `fp8_paged_mqa_logits` | FP8 / M890 | 64, 128 | 8, 32, 64 |
| `int8_paged_mqa_logits` | INT8 / 810E only | 64, 128 | 32, 64 |
| `fp8_fp4_paged_mqa_logits` | MXFP4 / M890 | 128 | 32, 64 |
| `get_sparse_mqa_logits_metadata` | INT8 / 810E; MXFP4 / M890 | Fixed 128; no D argument | Fixed 32; no H argument |
| `fp8_fp4_sparse_mqa_logits` | MXFP4 / M890 | 128 | 32 |
| `int8_sparse_mqa_logits` | INT8 / 810E only | 128 | 32 |
| `get_paged_sparse_mqa_logits_metadata` | INT8 / 810E; MXFP4 / M890 | Fixed 128; no D argument | Fixed 32; no H argument |
| `fp8_fp4_paged_sparse_mqa_logits` | MXFP4 / M890 | 128 | 32 |
| `int8_paged_sparse_mqa_logits` | INT8 / 810E only | 128 | 32 |
| `int8_mqa_avg_logits` | INT8 / 810E only | 128 | 4, 8 |
| `int8_paged_mqa_avg_logits` | INT8 / 810E only | 128 | 4, 8 |
| `fp8_mqa_avg_logits` | FP8 / M890 | 64, 128 | 4 |
| `fp8_fp4_mqa_avg_logits` | FP8 / M890 | 64, 128 | 4 |
| `fp8_fp4_mqa_avg_logits` | MXFP4 / M890 | 128 | 4, 8 |
| `fp8_paged_mqa_avg_logits` | FP8 / M890 | 64, 128 | 4 |
| `fp8_fp4_paged_mqa_avg_logits` | MXFP4 / M890 | 128 | 4, 8 |
| `fp8_fp4_paged_mqa_moba_logits` | Q8K4 / M890 | 256 | 32 |
| `fp8_fp4_paged_mqa_moba_logits_topk` | Q8K4 / M890 | 256 | 32 |
| `fp8_fp4_paged_mqa_moba_logits_ragged` | Q8K4 / M890 | 256 | 32 |
| `fp8_fp4_paged_mqa_moba_logits_topk_ragged` | Q8K4 / M890 | 256 | 32 |

Compute and explicit paged metadata enforce the head counts above.
The dense metadata stub performs no validation. Sparse metadata has no D/H
arguments and targets its fixed-layout compute APIs.

## Complete Python API signatures

The following signatures match the current pybind exports in
`csrc/apis/attention.hpp` and are available under `deep_gemm`.
Compute functions return `torch.Tensor` by default. Both MoBA TopK functions
return a pair of tensors. The ragged MoBA logits function returns a list
of tensors, one per request.
`get_mqa_logits_metadata` is a compatibility stub returning `None`. Other
metadata tensors are opaque and must be produced and consumed by the same
backend/version. Parameter order and
defaults below are part of the Python API. `next_n` is encoded in the paged Q
shape rather than passed as a separate argument.

## Non-paged DSA indexer

```python
def get_mqa_logits_metadata(cu_seq_len_k_start, cu_seq_len_k_end, num_kv_tokens, num_heads) -> None: ...
def fp8_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, clean_logits=False, max_seqlen_k=0) -> torch.Tensor: ...
def int8_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, clean_logits=False, max_seqlen_k=0) -> torch.Tensor: ...
def fp8_fp4_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k, schedule_meta=None) -> torch.Tensor: ...
```

Legacy `max_seqlen_k=0` returns `[Q,K]` with global K columns; positive values
return `[Q,max_seqlen_k]` with columns relative to each query's start. MXFP4
requires a positive maximum. MXFP4 Q is `(int8[Q,H,64], int32[Q,H])`, KV is
`(int8[K,64], int32[K])`, for logical D128. Ordinary FP8 Q is `e4m3[Q,H,D]` and
KV is `(e4m3[K,D], float32[K])`. INT8 uses actual INT8 arithmetic, unlike the
packed MXFP4 storage container.

Weights have shape `[Q,H]`, unit column stride and 16-byte aligned row stride.
Padded row views are accepted and packed before the existing PPU kernel.
FP8 computes `K_scale * sum_h(weights[h] * ReLU(dot(Q[h], K)))` in FP32.
Fold Q scales into the signed weights. H8 clamps K bounds to `[0,K]` and
skips empty or reversed windows. Handle zero query rows in the caller.
Dense MXFP4 takes ordered, nonnegative K bounds. Weighted MXFP4 supports
H32/H64 and logical D128. INT8 Q is
`int8[Q,H,D]`, KV is `(int8[K,D], float32[K])`; fold per-query/head Q
quantization scales into weights before calling the INT8 API. Return row stride is 1024-byte aligned;
logical shape does not include allocation padding.

`get_mqa_logits_metadata(ks,ke,num_kv_tokens,num_heads)` is a compatibility
stub returning `None`. It performs no metadata generation or argument
validation. `fp8_fp4_mqa_logits` accepts but ignores `schedule_meta` and always
uses the explicitly supplied `cu_seq_len_k_start` / `cu_seq_len_k_end`.

## Paged DSA indexer

Q values have shape `[Q,1,H,D_storage]`, context lengths are contiguous
int32 `[Q,1]`, and block tables have one int32 row per query with unit column
stride. On M890, weighted paged MQA supports page size 32 or
any positive multiple of 64 (for example 192, 256, 512 or 1024). On 810E,
weighted paged MQA supports positive multiples of 64. There is no fixed
128-token page-size cap. For pages of 64 or more tokens, tile loads
remain within a physical page.
810E page32 is rejected by metadata generation and compute due to an
actlize TSM cross-cube addressing issue. Logits have logical shape
`[Q,max_context_len]`. INT8 and legacy FP8 take Q values directly; MXFP4
takes `(packed_values, int32_scales[Q,1,H])`.

For every paged DSA call, `max_context_len` must be at least the largest
value in `context_lens`. It is output capacity, not a clipping limit:
scheduling follows the actual context lengths, and insufficient capacity
can cause out-of-bounds writes. The same requirement applies to paged AVG.
Use nonnegative lengths and a host-known upper bound to avoid a device reduction and synchronization.

```python
def get_paged_mqa_logits_metadata(context_lens, block_kv, num_sms, indices=None, metadata_extra=None) -> torch.Tensor: ...
def fp8_paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len, clean_logits=False, indices=None) -> torch.Tensor: ...
def int8_paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len, clean_logits=False, indices=None) -> torch.Tensor: ...
def fp8_fp4_paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len, indices=None) -> torch.Tensor: ...
```

`get_paged_mqa_logits_metadata(context_lens,block_kv,num_sms,indices=None,
metadata_extra=None)` requires an explicit `metadata_extra` tuple on both
PPU0010 (810E) and PPU0015 (M890), for DSA and AVG. Omitting it or passing
None raises an error, including when `indices` is supplied. The Python
signature retains the None default for argument ordering only; there is no
compatibility fallback or automatic shape inference. Pass the same current
SM count to metadata generation and execution.

Pass matching `indices` to metadata and logits. Weighted MXFP4 requires them.
FP8 H8/H32/H64 use a shared request-grouped backend when IDs are supplied
and schedule each query independently with `indices=None`.
INT8 H32/H64 accept optional IDs and schedule per query.
Metadata is opaque; do not construct or modify its internal format.

On M890, metadata generated with MXFP4 DSA indices schedules consecutive
request runs together. Metadata is an int32 tensor with two columns.
At full CU budget, H32 page64 uses six CTAs per CU for up to four
queries. For larger inputs, one scan builds both the five- and six-CTA
schedules in `8 * num_sms + 1` rows (313 rows on 39 CUs).

For these larger H32 page64 inputs, the scorer estimates work from the
query count and the table width capped at the output range. Even with a
full-width table, the scorer uses allocated KV pool capacity to estimate
page reuse when there are too few queries to fill the six-CTA grid with
full Q tiles. Increasing the pool to one page per two effective table
entries can then switch the scorer from two Q stages to one without
changing the live pages or metadata shape.

For example, with 39 CUs, 32 query rows, 4,096 columns per row and
`max_context_len=262144`, 65,535 pool pages select two Q stages and
195 workers. At 65,536 pages the scorer selects one Q stage and 234 workers.

For shorter tables, the six-CTA grid normally requires at least one pool
page per two table entries. When every worker has a full Q tile and each
row spans two to eight KV rotations, one page per Q tile suffices.
Long streams on the six-CTA grid can keep a full Q block in registers and
reuse KV for one additional row in the same request.

At full CU budget, H32 page128 uses six CTAs per CU for power-of-two
query counts from 32 through 4096. Other H32 configurations, including
reduced CU budgets, use five. H64 uses three. Single schedules have
`num_sms * tb_per_cu + 1` rows.
For a reusable buffer, copy and pass only the slice matching the returned
shape. Regenerate metadata when query counts, request groups or lengths
change, and recapture graphs after upgrading. The page table and cache
allocation sizes do not affect the metadata shape.

The logits kernel reconstructs Q blocks from request indices and context
lengths. It keeps BF16 head accumulation and BF16 output.
The implementation uses a fixed capacity of 128
query/head rows (four queries for H32, two for H64), masks incomplete blocks,
and can reuse KV data across query blocks of a run. Use a unique ID per query for
independent per-query scheduling in weighted MXFP4.

For weighted paged DSA, metadata generation accepts 1 to 65,536 flattened
query rows per call. This limit applies to Q, independently of the KV length.

For grouped FP8, metadata has shape `[num_workers + 1, 2]`. The worker count
depends on the SM count, H, D, page size and flattened query count Q.
Large H32 D128 batches reserve both grouped and single-query worker ranges.
When every request has one query and all contexts are nonempty, the GPU
balances KV splits across single-query workers and leaves the grouped range idle.
Otherwise it leaves the single-query range idle.
Execution may coalesce adjacent scheduling ranges into fewer CTAs.
With enough query rows and a small `max_context_len`, H32 may use independent
query workers while retaining the same metadata interface. Changing this
capacity can also change the FP8 compute tile or epilogue for the same live
lengths. Each row still uses its own `context_lens` value.
Unlike [upstream SM100](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/attention.hpp), do not assume `[num_sms+1,2]`.
If preallocating, use `torch.empty_like` on metadata generated with matching
`metadata_extra`, Q, page size, `num_sms` and presence of `indices`. Copies and
views passed to logits must preserve its exact shape. Regenerate metadata
when indices or lengths change; capture generation and any copy before logits
for graph replay.

### Request indices and MTP / ragged integration

`indices` is a contiguous GPU int32 tensor of shape `[Q]`, on the same device
as `context_lens`. **`indices[i]` identifies the real request that owns query
row `i`.** It is not the query-row number, KV page number, selected Top-K
index, context length, or number of draft tokens. IDs may be local request
numbers or stable request-pool IDs; distinct requests in a call must have
distinct IDs. An ID is a grouping label, not an index into `block_table`.

Flatten query tokens in request order, keeping each request's rows consecutive.
Apply the same row order to packed Q, Q scales, weights, context lengths, block
tables and indices. The public weighted API always uses `next_n=1`, even for
MTP. For MXFP4, Q is `(int8[Q,1,H,64], int32[Q,1,H])`, weights are BF16 `[Q,H]`, and
context lengths are int32 `[Q,1]`. Do not put the MTP count in Q's second
dimension or in `metadata_extra[0]`.

For FP8 H8/H32/H64 and weighted MXFP4, consecutive equal IDs identify a request run
with a shared KV page mapping. Separate requests must never be combined just because their context
lengths match. Nonconsecutive occurrences of the same ID form separate runs;
the scheduler does not sort rows. Every block-table row in a request run must
refer to the same KV page mapping through the run's maximum context, including
pages beyond that query's own context length. Each output row uses its own context length.
FP8 accepts lengths in any order. MXFP4 uses the last length as the run's
KV bound, so the caller must place the maximum length last.
The block table remains **per query**, `[Q,max_pages]`, even with repeated IDs.

The following examples assume `request_block_table` contains one row per real
request and `device` is the Q/context device. Q, scales, weights and per-token
context lengths must already follow the indicated flattened order.

**No MTP: one query per request.** Here `Q=B`, so an arange is a valid real
request grouping:

```python
B = request_block_table.shape[0]
indices = torch.arange(B, device=device, dtype=torch.int32)
block_table = request_block_table  # [B, max_pages]
# Three requests: indices = [0, 1, 2].
```

If the caller already has unique request-pool IDs, use those IDs instead of
arange. Arange is appropriate here because each real request has exactly one
query, not merely because the public interface has `next_n=1`.

**Fixed MTP: N queries per request.** For request-major flattened rows,
`Q=B*N`; repeat each real request ID N times:

```python
B = request_block_table.shape[0]
request_ids = torch.arange(B, device=device, dtype=torch.int32)
indices = torch.repeat_interleave(request_ids, repeats=N).contiguous()
block_table = torch.repeat_interleave(request_block_table, repeats=N, dim=0)
# B=2, N=3: indices = [0, 0, 0, 1, 1, 1].
```

Flatten Q/scales/weights from `[B,N,...]` to query rows, retaining the singleton
`next_n` dimension for Q/scales. Supply each token's actual context length;
do not replace those lengths by a single request maximum. All context lengths
must use the KV cache's position units, including any sequence compression.

**Ragged verify: a different verify_lens for each request.** Set
`Q=sum(verify_lens)` and repeat each request ID by its actual verify count.
Do not use a fixed maximum draft count or reset every query to an independent
request:

```python
# Host-known lengths from the batch plan; query rows are request-major.
verify_lens_cpu = [3, 1, 2]
B = len(verify_lens_cpu)
Q = sum(verify_lens_cpu)
request_ids = torch.arange(B, device=device, dtype=torch.int32)
verify_lens = torch.tensor(verify_lens_cpu, device=device, dtype=torch.int32)
indices = torch.repeat_interleave(
    request_ids, verify_lens, output_size=Q,
).contiguous()
block_table = torch.repeat_interleave(
    request_block_table, verify_lens, dim=0, output_size=Q,
)
# indices = [0, 0, 0, 1, 2, 2], NOT [0, 1, 2, 3, 4, 5].
```

The same formula handles uniform verify counts and ordinary decode counts of
one. A request with zero queries contributes no rows; skip the compute call
when the entire batch has `Q=0`. If a framework uses a fixed-size Graph buffer,
keep real rows correctly grouped; padding rows must have zero context and
separate dummy request IDs, with valid allocated Q/scale/weight/table rows.
Do not label padding as an unrelated real request.

**Common metadata and compute calls for all three scenarios:**

```python
metadata_extra = (1, num_heads, 128, torch.int8)  # M890 MXFP4, logical D128
schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
    context_lens, page_kv, deep_gemm.get_num_sms(),
    indices=indices, metadata_extra=metadata_extra,
)
logits = deep_gemm.fp8_fp4_paged_mqa_logits(
    (q_packed, q_scales), kv_cache, weights,
    context_lens, block_table, schedule_meta, max_context_len,
    indices=indices,
)
```

Always pass the same current grouping to both calls. The logits kernel selects
grouped scheduling from `indices` and checks the metadata shape against the
current CU budget. Regenerate metadata when the CU budget, contexts or grouping
change. For CUDA Graph replay with mutable contexts or
IDs, capture metadata generation before compute so replay rebuilds the
schedule from the current GPU tensors. Derive `Q`/`output_size` from host-known
batch planning information when available; avoid GPU `.item()` reads in the
hot path. Mask invalid logits using each query's own context length before
Top-K.

## Paged MoBA indexer on M890

```python
def fp8_fp4_paged_mqa_moba_logits(q, fused_kv_cache, block_table, start_pos) -> torch.Tensor: ...
def fp8_fp4_paged_mqa_moba_logits_topk(q, fused_kv_cache, block_table, start_pos, tile_size=0, sorted=False) -> tuple[torch.Tensor, torch.Tensor]: ...
```

These two calls handle one request. Supply the transformed query heads before
pooling. MoBA averages the 32 heads and computes a **signed** dot product
with each historical block key. It preserves negative scores and takes
no per-head weights. The Q8K4 prefill path quantizes the pooled query to
E4M3 internally. Up to four rows use the direct paged decode path with
normalized half products and FP32 accumulation.

- `q` is contiguous BF16 with shape `[rows, 32, 256]`.
- `fused_kv_cache` is a uint8 view of the indexer keys with shape
  `[pages, 16, 136]`. Each record contains 128 packed MXFP4 bytes and
  eight scale bytes, one per group of 32 channels. A page covers 16
  four-token blocks. The last two dimensions are contiguous. The base
  address and the page stride in bytes must be multiples of eight.
- `block_table` is a contiguous 1-D int32 map from logical pages to
  valid physical page IDs. Provide at least `ceil((start_pos + rows) / 64)`
  entries. All input tensors must reside on the same device.
- `start_pos` is the zero-based token position of the first query.
  The span satisfies `0 <= start_pos < start_pos + rows <= 10 * 2**20`.

For row `i`, the eligible logical block IDs are
`0 <= j < (start_pos + i) // 4`. The current block is handled by the
attention operator. The logits function returns FP32 scores with shape
`[rows, (start_pos + rows - 1) // 4]` and a row stride that may include padding. Ineligible
columns hold negative infinity. Request the full matrix only when needed.

```python
# Route directly from the paged indexer cache.
block_ids, positions = deep_gemm.fp8_fp4_paged_mqa_moba_logits_topk(
    q, fused_kv_cache, block_table, start_pos
)
```

Both outputs are int32. `block_ids` has shape `[rows, 511]` with `-1`
padding for missing history. `positions[i] == start_pos + i`. Both single
and ragged TopK accept `sorted=True` for decreasing FP32 score with ties
broken by increasing logical block ID, including ties at rank 511 across
shards. The default leaves order and tie selection unspecified and uses
the original dispatch. In that mode prefill uses
compressed scores and re-evaluates candidates near the cutoff at the
precision of the logits path. The fused API avoids retaining a dense
FP32 prefill matrix. With `tile_size=0` it chooses the query tile size
automatically. An explicit size must be a multiple of 64 from 64 to 4096.

### Ragged batches

```python
def fp8_fp4_paged_mqa_moba_logits_ragged(
    q, fused_kv_cache, block_table, cu_seqlens_q, start_positions
) -> list[torch.Tensor]: ...

def fp8_fp4_paged_mqa_moba_logits_topk_ragged(
    q, fused_kv_cache, block_table, cu_seqlens_q, start_positions, tile_size=0, sorted=False
) -> tuple[torch.Tensor, torch.Tensor]: ...
```

Concatenate the queries in request order. Pass cumulative query offsets
and starting token positions as integer sequences on the host. For a batch
of size `B`, `cu_seqlens_q` contains `B + 1` nondecreasing offsets starting
at zero and ending at `q.size(0)`. Each request must end at or before
10,485,760 tokens. Empty requests are allowed if at least one query remains.

Use an int32 device page table of shape `[B, max_pages]` with contiguous
columns. Each row maps the pages of one request. Size the table for the
longest nonempty request. Physical pages may be shared. Block IDs and
token positions are relative to each request.

```python
from deep_gemm.moba_native import RaggedMobaRouter

# Append 512 queries to one request and decode one token for another.
offsets = [0, 512, 513]
starts = [65536, 2048]
router = RaggedMobaRouter(offsets, starts, q.device, tile=512)
block_ids, positions = router(q, fused_kv_cache, block_table)
assert block_ids.shape == (513, 511)
assert positions.shape == (513,)
```

The reusable router has the same result layout as the ragged TopK function.
Use one caller stream per router and keep the request metadata fixed.
Copy the outputs before the next call if they must survive workspace reuse.
`router.workspace_bytes` excludes inputs and returned tensors.

For equal-size decode batches, set `fused_decode=True` on the reusable
router to try combined scoring and selection. The fast path handles one
to eight queries per request, equal start positions of at least 2048 and
an end position up to 1,048,576. Align the cache base and stride to 16
bytes. A 128-byte alignment enables additional packed and grouped kernels.
Check `router.fused_queries` after construction. Zero indicates regular
dispatch. For a supported batch the plan retains packed bins or bounded
candidate lists and resolves the cutoff without a dense FP32 score grid.

Pass the original logical page table, even for scattered allocations.
On long histories producer warps can group reads by physical page range.
They load each key tile once for the queries in a request and overlap
the next load with FP4 expansion and FP8 dot products. A consumer warp
compacts the candidates and restores logical block IDs. Only the read
schedule changes. The router keeps the causal tail in logical order and
leaves the page table and cache untouched.

`router.decode_stats` exposes device-side counts, bound bits and fallback
codes. Code 0 indicates regular selection, 1 a streaming rescan and 2 a
candidate radix pass. Highly variable key scales can cause frequent
rescans. Small batches can also be faster on the default path. Measure
the target distribution before opting in. Keep these statistics on the
device during graph capture.

For fixed prefill spans up to 1,048,576 tokens, `refine_topk=True` repeats
the compact cutoff comparison with FP32 products per group of 32 channels.
This reuses the existing workspace. A candidate already discarded in
another bin cannot be recovered. Neither option guarantees identical
membership across floating-point implementations at a tied cutoff.

The ragged logits function returns one FP32 matrix per request, with shape
`[0, 0]` for empty requests. Dense output size grows with the full history.
TopK bounds temporary score storage by splitting long histories into shards
of at most 1,048,576 tokens. It merges candidates across shards and
recomputes ambiguous boundary scores. On supported prefill shapes, a second
stream prepares K and finishes earlier selections alongside scoring. Both
streams rejoin before the caller reuses the workspace.

### Dynamic replay and proposal anchors

`DynamicMobaRouter` keeps the workspace and graph topology fixed. Supply
contiguous int32 device vectors for all request metadata. The router
always returns stable rankings for fresh queries. It uses the same BF16
queries and packed MXFP4 index keys described above.

```python
from deep_gemm.moba_native import DynamicMobaRouter

# q is [8, 32, 256]. pages is [4, 16384] for four resident request slots.
router = DynamicMobaRouter(8, 2, 1 << 20, q.device, max_query_len=4, num_slots=4)
offsets = torch.tensor([0, 4, 5], dtype=torch.int32, device=q.device)
starts = torch.tensor([8188, 4095], dtype=torch.int32, device=q.device)
slots = torch.tensor([3, 0], dtype=torch.int32, device=q.device)
anchors = torch.tensor([3, 4], dtype=torch.int32, device=q.device)
reuse = torch.zeros_like(starts)

def step():
    return router(q, fused_kv_cache, pages, offsets, starts,
                  request_indices=slots, anchor_rows=anchors, reuse=reuse)

stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    step()  # warm up all selected JIT entries before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        ids, positions = step()
    graph.replay()  # save the two anchors
    # Continue each request with one draft query, preserving the addresses.
    anchors.fill_(-1)
    reuse.fill_(1)
    offsets[1:].copy_(torch.arange(1, 3, device=q.device, dtype=torch.int32))
    starts.add_(torch.tensor([4, 1], device=q.device, dtype=torch.int32))
    graph.replay()
torch.cuda.current_stream().wait_stream(stream)
```

The first three capacities are total query rows, request count and maximum
context in tokens. Set `max_query_len` to the maximum appended rows per
request. Values up to four use a flat decode grid, including four-query
verification. A larger value also supports mixed prefill and short requests.
Choose a small set of capacity buckets for different context ranges. A
single 10M-capacity graph can serve shorter requests, but still launches
grids for its full capacity.

- `cu_seqlens_q` holds `max_requests + 1` nondecreasing offsets starting
  at zero. Its last entry is at most `max_rows`. Equal offsets denote empty
  requests. The entire batch may be empty. Unused query rows return -1
  for both IDs and positions. Each active span must fit the capacities.
- `start_positions` contains the exact first token position for each
  request. Update it after speculative rejection. If given exact end
  lengths, subtract the number of queries per request on the device.
- `request_indices` maps requests to rows of both the page table and
  anchor history. It defaults to the identity. Use distinct active slots
  when saving. Page tables must cover the maximum context and contain
  valid physical pages for all visible keys.
- `anchor_rows` contains a flattened query row per request or -1. A live
  anchor must belong to that request. It saves the position and 511
  ranked IDs. `reuse` uses nonzero entries to request reuse. Saving takes
  precedence. A missing anchor or a start before the anchor triggers
  fresh scoring. A live request starting before its saved position
  invalidates that anchor even if reuse is disabled. Advancing again
  does not restore it. Empty spans leave the slot unchanged. Omit both
  arguments for ordinary stable routing.
- A reuse step retains the highest-ranked anchor prefix that still fits,
  then appends newly completed blocks in increasing logical ID order.
  The result preserves the anchor order for the retained prefix.
  `router.reuse_anchors(offsets, starts, request_indices=slots)` performs
  only that operation without Q, K or a page table. It returns -1 IDs
  and positions for missing or rolled-back requests.
- To share anchors between separately captured graphs, construct the
  second router with `history=router.history`. This contiguous int32
  tensor has shape `[num_slots, 512]` and starts filled with -1. Invalidate
  released slots with `router.reset(slots)` before reassigning them.
  Use `router.reset()` for all slots. Keep each layer's history separate.

Capture after warmup. Reuse the same tensor addresses and optional
argument set. Mutate their contents on the caller stream, including page
maps, query offsets, slots and anchor actions. Copy results before the
next call if needed. Order all accesses to shared history on one stream
or with explicit events.

For pure decode or four-query verification, capture a separate plan with
`max_query_len=1` or `4`. Mixed plans retain their fixed launch grid.
Empty requests, reused rows, requests with at most four queries and
empty K shards bypass the full prefill producer. Dense tiles keep the
balanced schedule. The explicit-scale handler also checks the live span.

Ordered prefill keeps compressed scores for one query tile and one
bounded K shard. For fewer than 16384 padded block columns, it uses
24-bit prefixes (16 bits on the explicit-scale path). It resolves
ambiguous prefixes among the winners and at the cutoff with exact MMA
replay. For wider tiles, each 16-key page uses a 16-bit peak and one
byte per key. A page whose clipping could affect selection contributes
all its visible keys. Across shards, a certified prefix floor filters
later pages. The final merge replays surviving candidates from the
paged cache and ranks by the exact score and the logical block ID.

If a shortlist overflows or the page pilot cannot certify a floor, a
streaming selector visits the affected shard in 512-key chunks. An
entire row can require replay in this case. Neither prefill path writes
a dense FP32 score matrix. Up to four direct decode queries retain their
existing FP32 scratch. `tile=0` uses up to 1024 rows. `workspace_bytes`
excludes the returned tensors and persistent 2048 bytes per history slot.

### Split FP8 Verify4 on M890P

Use this entry for four consecutive causal queries per request. It accepts
a separate E4M3 block cache and one FP32 scale per block. No conversion to
MXFP4 is required. The other paged MoBA APIs keep their original layouts,
score ordering and padding conventions.

```python
from deep_gemm.moba_native import probe_verify4_scan_order

rows, capacity = q.shape[0], 192 * 1024
# Run once before graph capture, or supply the serving runtime's tile order.
order = probe_verify4_scan_order(rows, capacity, q.device)
nbytes = deep_gemm.get_moba_verify4_workspace_size(rows, capacity, compressed=True)
work = torch.empty(nbytes, dtype=torch.uint8, device=q.device)
out = torch.empty((rows, 511), dtype=torch.int32, device=q.device)

def verify():
    return deep_gemm.fp8_split_paged_mqa_moba_topk_verify4(
        q, route_keys, route_scales, req_to_token, slots, lengths,
        topk=511, max_context_len=capacity, scan_order=order,
        compressed=True, workspace=work, out=out,
    )

verify()  # Warm the three on-demand JIT entries before capture.
```

| Input | Layout |
| --- | --- |
| `q` | BF16 `[R, 32, 256]`, unit feature stride, each head and row 8-byte aligned, R a positive multiple of 4 up to 65532 |
| `route_keys` | E4M3FN or its raw uint8 bytes `[N, 256]`, 16-byte aligned |
| `route_scales` | Nonnegative finite FP32 `[N]` |
| `req_to_token` | int32 `[requests, capacity or larger]`, unit last stride, optional row padding |
| `slots`, `lengths` | int64 and int32 `[R]` respectively. Same slot for all four rows in a quartet, increasing token lengths including the current token |
| `scan_order` | Optional int32 permutation of `ceil(capacity / 2048)` tiles. Omit to use the probed DeepSelect order |
| `workspace`, `out` | Optional disjoint uint8 scratch aligned to 16 bytes and int32 `[R, 511]` result |

All tensors are on the same device. Only Q and the request table may
have padding. For example, `qk.view(R, 33, 256)[:, :32]` has strides
`(8448, 256, 1)` and can be passed directly. Provide finite queries and keys. Supply only valid cache
mappings for completed blocks. Logical block `i` uses physical cache row
`req_to_token[slot, 4*i + 3] >> 2`. For a length L above 2048 the first
`(L - 1) // 4` completed blocks are eligible. Dense rows with L at most 2048
and inactive slots use zero-filled outputs. The result contains logical
block IDs. Rows outside the configured capacity are unsupported. A zero
`max_context_len` selects the request table width capped at 196608 tokens.

The Top511 set uses descending FP32 scores, with cutoff ties awarded to
the earliest positions in scan order. The final list is emitted in that
same scan order, including the strict winners. Within a tile, IDs increase.
Unsorted DeepSelect order depends on the wheel, row count and score width.
When omitted, the order is probed once per device, row count and number
of 512-column tiles. A final partial tile is padded to 512 scores for the
probe. Warm up each shape outside graph capture. The probe checks both
full and partial ties and raises if the installed wheel is incompatible.
To avoid the dependency or share a serving runtime's validated permutation,
pass `scan_order` explicitly. For increasing logical tile order, use
`torch.arange((capacity + 2047) // 2048, device=q.device, dtype=torch.int32)`.
Keep an explicit permutation alive for the lifetime of its captured graph.

The first kernel reduces the 32 heads in FP32 and packs four E4M3
residuals per query. The second uses one K load for each quartet, evaluates
eight K=32 panels and applies the query and block scales. The default V2
epilogue retains the high 16 bits of each monotone FP32 key. The selection
kernel locates the boundary with 10+6 radix bits, accepts strict winners
and replays the original MMA only for a partially selected boundary bin.
A bin with up to 512 entries uses one round of exact comparisons.
For a wider sparse bin, the CTA gathers up to 2,048 logical IDs at a
time. Each warp replays up to 16 candidates together even when their
original columns are far apart. Up to 1,024 IDs and their exact low
halves fit in the unused part of the shared histogram. Larger batches
pack each ID and its low half into two consumed 16-bit score slots.
If the consumed prefix cannot fit both fields, batches write only the
low halves in place and keep the bitmap. For bins with at least 4,096
candidates and an average of at least 20 candidates per occupied
32-column word, the CTA replays uncached 16-column tiles directly in
place. The final scan always uses logical column order within the
specified tile permutation, independent of reservation order.
No full FP32 score matrix is allocated in V2. Set `compressed=False`
for V1 with FP32 scratch and a 12+10+10 radix selection.

The scratch size in bytes is `R * (1028 + W * element_size)`, with
`W = 16 * ceil(capacity / 64)` and `element_size` equal to 2 or 4 for V2
or V1. The 1028 bytes hold the query fragments and one scale. Reuse the
same buffers on a single stream. For graph replay, keep all shapes,
addresses, capacity and mode fixed. Update device contents in place.


### MXFP4 Verify4 on M890P

```python
ids = deep_gemm.fp8_fp4_paged_mqa_moba_topk_verify4(
    q, route_keys, req_to_token, slots, lengths,
    topk=511, max_context_len=capacity, scan_order=order,
    compressed=True, workspace=work, out=out,
)
```

This entry uses the Split FP8 Verify4 query and metadata contract above.
It takes one uint8 key tensor. Each physical row holds 128 packed E2M1
bytes (even channel in the low nibble) followed by eight E8M0 bytes,
one per group of 32 channels. Use finite scales and finite FP32 scores.
Both storage layouts require 8-byte base alignment.

* A contiguous `[N, 136]` block cache.
* A `[pages, 16, 136]` view with contiguous rows within each page. The
  page stride may include padding and must be a multiple of 8 bytes.

The mapping `req_to_token[slot, 4*i+3] >> 2` is a physical block ID in
either layout. Each warp loads packed keys in MMA operand order and
shares each key across the four query rows. The scoring
kernel interleaves the FP4 MMA projections used by `fp8_vector_pipe_row`
with FP8 dots over the four query residuals. When all active exponents
fit the E4M3 window, the projection already includes the K scale.
This path exchanges only validity bits for masking and retains the
same FP32 residual reduction order. If any active exponent is
outside [122, 133], that warp expands unscaled E2M1 values and applies
each K32 scale in FP32 before the reduction. For E8M0 bytes 224
through 254 the kernel accumulates those groups separately at 2^-32
scale and restores the exponent after applying the query scale. This
leaves headroom for cancellation between large terms. No expanded cache
is stored in device workspace.

Use the same `get_moba_verify4_workspace_size` and `probe_verify4_scan_order`
as for Split FP8. Selection scans the high 16 bits of each sortable score.
The last query in a quartet sets the visible prefix, rounded up to a
16-column tile. Spare space at the end of each row holds low bits for
complete 32-column groups, up to half the score width. The cache shrinks
gradually as the prefix grows past half capacity. A fully cached row
requires no replay. Otherwise a bin with up to 512 entries gathers and
replays its boundary IDs. Wider bins reuse cached low bits for individual
candidates and replay uncached columns. The layout is chosen on device
at each replay.

The exact ordering target is the FP32 selection on the given
MXFP4 cache. Quantizing a different cache to MXFP4 can change the chosen
set of blocks. Use `compressed=False` to compare against the full FP32
score workspace with the same MXFP4 keys.


### Compilation and profiling

Warm up each required shape before graph capture. Host dispatch selects
the preparation, scoring and selection kernels for the current tile.
The offline JIT builds one entry per selected specialization on a cache
miss. The cache key includes the template arguments, header contents and
compiler options. Addresses, stream and grid dimensions are launch data.
The standard compile-only mode populates the cache without launching
kernels or modifying the workspace.

The optional PPU0015 instruction schedule
requires a matching compiler and assembler. Set `DG_MOBA_ROW_ISA=0`
before the first call to use the compiler schedule. Existing callers
that manage their own buffers can keep using
`deep_gemm.moba_native.MobaRouter` with `indexer="fp8_vector_pipe_row"`.

Set `PPU_LIB_SHOW_PARAMS=1` to record the public single-span and ragged
TopK calls, including multi-shard spans. Ragged dense logits produce one
record per nonempty request. The reusable plans, dynamic metadata and
Verify4 use separate tests. Set `show_log=1` for the single-shard path
to print its padded key width, tile, record size and windowing decision.
Replay a recorded shape with

```bash
python tests/run_deep_gemm.py --format 'PagedMqaMobaLogits,data_type:fp4,seq_len_q:129,start_pos:4095,page_stride:11776,topk:1,tile_size:64'
```

The record includes the tile and the cache stride in bytes. Ragged TopK
adds `cu_seqlens_q` and `start_positions` as host integer lists. The
`sorted` field defaults to zero for records from the original path.
`topk:0` selects dense logits and `topk:1` selects block IDs and positions.
Replay regenerates signed keys and a page map. It does not capture input
values, physical page IDs, or private workspace timing calls.

## Sparse indexer

Sparse APIs compute logits only for the caller's selected KV blocks. Both
non-paged and paged layouts support **INT8 on 810E** and **MXFP4 on M890**,
with **H32, logical D128, BF16 weights and BF16 output**. Despite their names,
`fp8_fp4_*sparse_mqa_logits` accept packed MXFP4 only; ordinary FP8 sparse is
not implemented. Sparse INT8 does **not** accept FP32 weights, unlike dense
INT8. None of the four sparse compute APIs accepts `clean_logits`,
`logits_dtype`, `max_seqlen_k` or `max_context_len`.

### Signatures and format selection

```python
def get_sparse_mqa_logits_metadata(cu_seq_len_k_start, cu_seq_len_k_end, num_kv_tokens, sparse_kv_block_indices, qk_dtype, sparse_block_kv, use_unaligned_ks=False) -> torch.Tensor: ...
def fp8_fp4_sparse_mqa_logits(q, kv, weights, metadata, num_max_sparse_blocks, sparse_block_kv, use_unaligned_ks=False) -> torch.Tensor: ...
def int8_sparse_mqa_logits(q, kv_s, weights, metadata, num_max_sparse_blocks, sparse_block_kv, use_unaligned_ks=False) -> torch.Tensor: ...
def get_paged_sparse_mqa_logits_metadata(context_lens, block_table, indices, page_kv, sparse_kv_block_indices, qk_dtype, sparse_block_kv) -> torch.Tensor: ...
def fp8_fp4_paged_sparse_mqa_logits(q, kv_cache, weights, metadata, num_max_sparse_blocks, sparse_block_kv) -> torch.Tensor: ...
def int8_paged_sparse_mqa_logits(q, kv_cache, weights, metadata, num_max_sparse_blocks, sparse_block_kv) -> torch.Tensor: ...
```

Both metadata builders require **`qk_dtype=torch.int8`**: this is the storage
dtype of true INT8 and packed MXFP4. The current device determines the
architecture-specific scheduling configuration; the selected compute API
and Q/K layout determine the quantization format. Metadata does not quantize
Q/K, inspect Q/K values or infer the format from the dtype hint alone. There
is no `metadata_extra` argument for either sparse metadata builder.

Sparse metadata and compute use the **caller-selected current device**;
they do not switch devices to match an input tensor. Before either call,
select the intended device (for example, with `torch.cuda.device(...)`),
keep all inputs and metadata on that device, and configure its CU budget.
Generate and consume metadata with matching device and scheduling settings.

Let `Q` be the flattened query count, `K` the non-paged KV pool length,
`C=num_max_sparse_blocks`, `B=sparse_block_kv`, and `P=page_kv`.

| Compute API | Q | KV | Weights |
| --- | --- | --- | --- |
| `int8_sparse_mqa_logits` | `int8[Q,32,128]` | `kv_s=(int8[K,128], float32[K])` | Contiguous `bfloat16[Q,32]` |
| `int8_paged_sparse_mqa_logits` | `int8[Q,1,32,128]` | Fused `uint8[pages,P,1,132]` | Contiguous `bfloat16[Q,32]` |
| `fp8_fp4_sparse_mqa_logits` | `(int8[Q,32,64], int32[Q,32])` | `(int8[K,64], int32[K])` | `bfloat16[Q,32]` |
| `fp8_fp4_paged_sparse_mqa_logits` | `(int8[Q,1,32,64], int32[Q,1,32])` | Fused `uint8[pages,P,1,68]` | `bfloat16[Q,32]` |

INT8 Q/K values are signed quantized integers; K scales are positive finite
FP32 values per KV token. Fold positive per-Q/head Q scales into weights
exactly once, then pass BF16 weights. The kernel uses INT32 dot products and
the BF16 epilogue convention of dense `int8_mqa_logits`; an FP32 mathematical
reference must account for BF16 intermediate rounding. Conceptually, INT8
computes `k_scale[k] * sum_h(weights[q,h] * relu(dot(q[q,h],k[k])))`.
The epilogue converts dot products to BF16 with ReLU, accumulates weighted
heads in BF16, then applies BF16-rounded K scales before the cross-lane
BF16 head reduction. MXFP4 scale words
pack the four E8M0 scale bytes for D128 at granularity 32 into `int32`.

Q, non-paged K/scales, selected indices and metadata must be contiguous;
all inputs must reside on the same device. For MXFP4, weights may also be
padded row views with unit column stride and 16-byte-aligned row stride;
they are packed by the host wrapper. INT8 weights must already be contiguous.
Paged cache contents are contiguous within each page, with an optional gap
between pages as described below.

All four sparse compute APIs require **16-byte-aligned base addresses** for
Q payloads, non-paged K payloads or the paged KV cache, all separate Q/K
scale tensors, weights (including padded MXFP4 views), and metadata.
Contiguity does not imply base-address alignment: an otherwise contiguous
view may have an unaligned storage offset, and `.contiguous()` can return
that same view. Copy into a fresh allocation (for example, `.clone()`) to
realign such inputs. These checks inspect addresses only and do not
synchronize the device.

### Selected blocks and non-paged windows

- `B` is **8 or 16**. `C` is positive, divisible by 4 and at most 4096.
  `Q` must be positive; a non-paged KV pool must be nonempty.
- `sparse_kv_block_indices` is contiguous `int32[Q,C]`. Each row's **valid
  prefix is strictly increasing and unique**. Unused suffix entries may be
  padding; duplicate IDs are not allowed inside the valid prefix.
- Non-paged `cu_seq_len_k_start` / `cu_seq_len_k_end` are contiguous,
  nonnegative `int32[Q]`. The effective bounds are
  `ks=min(start,K)`, `ke=max(ks,min(end,K))`. The valid selected-block count is
  `min(C, ceil_div(ke-ks,B))`; there is no separate per-row count argument.
- Non-paged block IDs use the global KV grid. With `use_unaligned_ks=False`,
  block `b` starts at `b*B`, and every nonempty effective window (`ke > ks`)
  must satisfy `ks % B == 0`; otherwise metadata generation triggers a
  device-side assertion. Empty windows do not require an aligned start.
  With `True`, block `b` starts at `b*B + ks%B`.
  Use the same flag for metadata generation and compute; enable it when
  selecting blocks anchored to an unaligned request start.

Selected blocks must reference allocated KV storage. Empty query windows
are supported but have no valid output candidates. INT8 handles odd Q and
partial physical KV tails without input padding. For non-paged MXFP4, pad
the physical K/scales allocation to cover every selected full block; retain
the actual valid window bounds so tail tokens remain masked.

### Paged request mapping and cache layout

Paged sparse metadata takes contiguous `context_lens: int32[Q]` or
`int32[Q,1]`, contiguous `indices: int32[Q]`, and
`block_table: int32[Q,max_pages]` with column stride 1. Page-table rows
may have non-overlapping padding. Logical page indices are bounded by
`max_pages` even when the physical row stride is larger.
`max_pages` must be positive and cover every accessed logical page, matching
the upstream sparse API. All-zero context lengths are allowed, but the
table must still have positive column capacity; `[Q,0]` is rejected.
Empty windows do not read page-table entries.
`indices[q]` is a request ID used for query pairing, not a row index into a
request-level page table: expand the page table to one row per flattened Q.

On M890, P128 Block8 keeps dense prefixes merged. For scattered IDs,
the builder uses sampled overlap and the last wave to choose between
merging pairs and scheduling individual queries. Both schedules process
every valid candidate.

The merge schedule pairs adjacent queries within each request-ID run. Paired
queries must have the **same logical-to-physical page mapping**: metadata
resolves their merged blocks using the first query's page-table row.
Request IDs may recur in separate runs such as `0,1,0`; pairing does not
cross those run boundaries. Multiple speculative queries per request must
be flattened into Q rows; the compute Q tensor still has `next_n=1`.

Paged block IDs are request-local logical block numbers. For each Q, the
valid block count is `min(C,ceil_div(context_lens[q],B))`. Context lengths
must be nonnegative; zero contexts produce no valid candidates. For a
selected token's logical position `t`, the physical location is:

```text
physical_page = block_table[q, t // P]
token_in_page = t % P
```

Page IDs must reference allocated cache pages. Different logical pages may
alias the same physical page. Paged sparse has no `use_unaligned_ks`: page
boundaries are aligned to sparse blocks. `P` must be positive and divisible
by `B`. The dense paged API's 810E page32 restriction does **not** apply to
the separate INT8 sparse kernel; sparse tests cover page32/64/128 and other
multiples of B.

The fused cache is **structure-of-arrays within each page**, even though
its tensor view has a trailing `value_bytes+4` dimension:

```text
INT8 page:  [P * 128 signed K bytes] [P * 4 FP32 K-scale bytes] [optional padding]
MXFP4 page: [P *  64 packed K bytes] [P * 4 packed MX-scale bytes] [optional padding]
```

Do not interleave each token's values and scale. Use `stride(1)=132` for
INT8 or `68` for MXFP4 and `stride(3)=1`. The physical page stride in bytes
must cover the complete page and be a multiple of 128. Both formats require
the 16-byte base-address alignment described above. The page
size used to build metadata must equal the compute cache's `size(1)`.
For both formats, P must fit int32 and `pages*P` must fit uint32. The page
stride in bytes must fit uint32 for INT8 and int32 for MXFP4. The block-table
width and row stride must fit uint32.

### Output slots, alignment and top-k

Set `L=C*B` and `S=round_up(L,512)`. All sparse outputs are BF16 with
physical row stride **S elements (1024-byte row alignment)**, but the
current return shapes differ:

| Format | Returned shape | Padding exposure |
| --- | --- | --- |
| MXFP4, either layout | `[Q,L]` | Allocation padding is sliced off; row stride remains S |
| INT8, either layout | `[Q,S]` | Padding columns `[L,S)` are exposed and unspecified |

Use `logits[:, :L]` for a common logical view. A width larger than 512 is
rounded **up**, never truncated: for example, L=640 gives S=1024.
Do not assume either returned view is densely packed by its logical width.
For MXFP4, both APIs require `Q*S <= 2**32` and reject larger shapes before
output allocation to prevent 32-bit element-offset overflow. INT8 uses
64-bit output offsets.

Column `j` represents selected slot `j//B` and token offset `j%B`, not a
KV token ID. Recover the token coordinate with:

```text
non-paged: t = sparse_kv_block_indices[q,j//B] * B + j%B
           add ks[q]%B when use_unaligned_ks=True
paged:     t = sparse_kv_block_indices[q,j//B] * B + j%B  # request-local
```

Before top-k, mask unused selected slots, tokens outside `[ks,ke)` or
`[0,context_lens[q])`, and INT8 output padding. These entries are not
initialized to zero or negative infinity. Valid tokens need not form a
contiguous prefix of output columns; use an explicit mask or compaction
when a valid-length prefix is insufficient. After top-k, map the returned
column through the selected-block list; for paged attention, keep the
request-local coordinate or resolve through the page table as required by
the downstream interface. The library does not run top-k internally.

### Integration examples and metadata lifetime

```python
# 810E non-paged INT8. Q/K and their scales have already been quantized.
# q_int8: [Q,32,128], k_int8: [K,128], k_scale: FP32 [K].
# selected_blocks: int32 [Q,C], ks/ke: int32 [Q].
weights = (head_weights.float() * q_scale.float()).to(torch.bfloat16).contiguous()
C = selected_blocks.size(1)
B = 16
# With use_unaligned_ks=False, every nonempty effective window requires ks % B == 0.
meta = deep_gemm.get_sparse_mqa_logits_metadata(
    ks, ke, k_int8.size(0), selected_blocks, torch.int8, B,
    use_unaligned_ks=False)
logits = deep_gemm.int8_sparse_mqa_logits(
    q_int8, (k_int8, k_scale), weights, meta, C, B,
    use_unaligned_ks=False)
logical_logits = logits[:, :C * B]  # Still mask invalid candidates.

# 810E paged INT8. context_lens/indices are [Q]; block_table is [Q,max_pages].
# q_paged is contiguous [Q,1,32,128]; cache uses the page-local SoA layout above.
meta_paged = deep_gemm.get_paged_sparse_mqa_logits_metadata(
    context_lens, block_table, indices, kv_cache.size(1),
    selected_blocks, torch.int8, B)
logits_paged = deep_gemm.int8_paged_sparse_mqa_logits(
    q_paged, kv_cache, weights, meta_paged, C, B)
```

On M890, generate metadata on that device with the same builders and
`qk_dtype=torch.int8`, then use the MXFP4 tuples and cache layout above:

```python
logits_fp4 = deep_gemm.fp8_fp4_sparse_mqa_logits(
    (q_packed, q_mx_scales), (k_packed, k_mx_scales),
    weights_bf16, meta_fp4, C, B, use_unaligned_ks=False)
logits_paged_fp4 = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
    (q_paged_packed, q_paged_mx_scales), fp4_cache,
    weights_bf16, meta_paged_fp4, C, B)
```

Metadata is an opaque device `uint8` tensor. Generate and consume it with
the same device, backend version, Q count, C/B, page configuration and
`get_num_sms()` setting. Do not transfer a schedule between 810E and M890
or interchange paged/non-paged metadata. Buffer-size checks do not establish
that its contents match the compute call.

`deep_gemm.set_num_sms()` and `get_num_sms()` apply to the current device;
each device retains its own CU budget. Setting the budget to `0` restores
that device's default. Rebuild metadata after changing the budget.

Regenerate metadata when selected blocks, windows, request IDs or page-table
mappings change. For graph replay with changing inputs, capture metadata
generation before compute rather than capturing compute with a stale
schedule. Warm up the matching metadata builder on **each device/stream**
before its first graph capture to initialize that stream's workspace; use
the same stream for warmup and capture and order producers before consumers.
Q/K values and weights can change without rebuilding metadata if their
shapes, storage interpretation and all scheduling inputs remain compatible.

## AVG indexer

### INT8 on 810E

```python
def int8_mqa_avg_logits(q, kv, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k) -> torch.Tensor: ...
def int8_paged_mqa_avg_logits(q, fused_kv_cache, context_lens, block_table, schedule_meta, max_context_len) -> torch.Tensor: ...
```

Both entry points support H4/H8, logical D128 and BF16 output only.
`q` is `(q_int8, q_scales)`: contiguous signed INT8 values and contiguous
FP32 scales shaped exactly like `q_int8.shape[:-1]`. Scales are nonnegative
quantization factors, not head weights or the optional post-reduction
`q_scale` of the FP8/FP4 API. No additional post-reduction scale is accepted.
The represented operands are `Q = q_int8 * q_scales` and
`K = k_int8 * k_scales`; the result is
`sum_h(ReLU(dot(Q_h, K))) / sqrt(D)`, with no division by H.
INT32 dot products are dequantized and reduced in FP32, then rounded once
to BF16 at the output. The kernel does not quantize its inputs.

Nonpaged `kv` is `(k_int8[K,D], k_scales[K])`; `[K,1]` scales are also
accepted. Q is `[Q,H,D]`; start/end arrays must both be INT32 `[Q]` vectors.
`max_seqlen_k > 0` is required, as for the other AVG entry points.
Paged Q is `[B,N,H,D]`, N=1–6. The fused cache follows the existing INT8
layout below: all value rows of a physical page, then its FP32 scales.
810E page sizes must be positive multiples of 64; page32 remains unsupported.
Build metadata with `metadata_extra=(N,H,D,torch.int8)` and the same
`deep_gemm.get_num_sms()` used by execution. No metadata API change is needed.
Context lengths are `[B,N]`. Each row's last length must be its maximum:
`context_lens[b,N-1] == max(context_lens[b,:])`. Scheduling uses that last
entry, so an ordering such as `[257,1]` can leave valid logits unwritten.
Also ensure `max_context_len >= max(context_lens)` across all rows and tokens.

Metadata and compute use the caller-selected current device and stream;
they do not switch devices to match Q. Select the input device (for example,
with `torch.cuda.device(...)`) before generating metadata and invoking either
API, and keep all inputs and metadata on that device. Paged request indices are
unsupported and out-of-range logits require external masking.

### FP8/FP4 on M890

`fp8_fp4_paged_mqa_avg_logits` accepts MXFP4 only (packed int8 values and
required int32 Q scales); ordinary FP8 and missing Q scales are rejected.
Use `fp8_paged_mqa_avg_logits` for ordinary FP8 paged AVG. The nonpaged
`fp8_fp4_mqa_avg_logits` continues to accept both FP8 and MXFP4.

```python
def fp8_mqa_avg_logits(q, kv_s, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k, q_scale=None, logits_dtype=torch.bfloat16) -> torch.Tensor: ...
def fp8_fp4_mqa_avg_logits(q, kv, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k, q_scale=None) -> torch.Tensor: ...
def fp8_paged_mqa_avg_logits(q, fused_kv_cache, context_lens, block_table, schedule_meta, max_context_len, indices=None, logits_dtype=torch.bfloat16) -> torch.Tensor: ...
def fp8_fp4_paged_mqa_avg_logits(q, fused_kv_cache, context_lens, block_table, schedule_meta, max_context_len, indices=None) -> torch.Tensor: ...
```

MXFP4 AVG supports 4 or 8 Q heads; FP8 AVG supports 4. The head reduction
is a sum followed by `1/sqrt(head_dim)` (and optional nonpaged `q_scale`),
without division by the number of heads.

`fp8_fp4_mqa_avg_logits` and `fp8_fp4_paged_mqa_avg_logits` return BF16
and have no `logits_dtype` argument, for both H4 and H8. The separate
`fp8_mqa_avg_logits` and `fp8_paged_mqa_avg_logits` retain `logits_dtype`
(BF16 by default, or explicit FP32). Use those FP8 entries when selecting
an FP8 output dtype.
The FP8-only APIs take Q as a tensor. The `fp8_fp4_*` APIs take Q as a tuple:
`(fp8_values, None)` for non-paged ordinary FP8, or
`(packed_fp4_values, int32_mx_scales)` for MXFP4. The paged tuple API accepts
only the latter. All non-paged AVG inputs require compressed output
(`max_seqlen_k > 0`);
`max_seqlen_k` is mandatory for both FP8 and FP4. Nonpaged `q_scale` remains
optional (FP32 scalar or `[Q]`); paged AVG has no extra q_scale. AVG does not
support request indices. All AVG variants omit the `clean_logits` parameter.

Paged Q is `[B,N,H,Dstorage]`, N=1–6 for AVG and N=1 for weighted calls.
Context lengths are `[B,N]`. Build AVG metadata with the actual N, logical
head dimension and dtype: `metadata_extra=(N,H,128,torch.int8)` with H=4 or 8
for MXFP4 on M890, `(N,4,D,torch.float8_e4m3fn)` for FP8. D is always logical.
For each row, the last context length must be the row maximum:
`context_lens[b,N-1] == max(context_lens[b,:])`. The scheduler uses that
last entry to determine the KV range for all N query tokens. Increasing
prefix lengths satisfy this condition; an ordering such as `[257,1]` does
not and can leave valid logits unwritten. Also ensure
`max_context_len >= max(context_lens)` across all rows and tokens.
Callers must keep the hint consistent with Q. The implementation checks N
and selected scheduling constraints, but does not detect every incorrect
H/D/dtype hint; a successful call does not prove the hint is correct. Multiple speculative tokens remain
supported for AVG; weighted callers flatten them into query rows.

On M890, paged AVG supports page sizes P=16, P=32 and any positive multiple
of 64 for FP8 (4 heads) and MXFP4 (4 or 8 heads).

Scaled paged caches use byte views `[pages,P,1,value_bytes+4]`. Each page
contains all P data rows followed by all P four-byte scales, with optional
page-stride padding. This is not an interleaved data+scale row layout.

`fp8_paged_mqa_avg_logits` accepts both KV cache layouts at every supported
page size.

| Storage | Shape | Contents of a physical page |
| --- | --- | --- |
| `torch.uint8` | `[pages,P,1,D+4]` | P E4M3 rows followed by P FP32 scales |
| `torch.float8_e4m3fn` | `[pages,P,1,D]` | P unscaled E4M3 rows |

Both layouts use the same metadata and require a page stride that is a
multiple of four bytes. Keep the cache on the same device as Q.
Unscaled E4M3 is equivalent to using unit K scales.

AVG integration must omit `clean_logits` and supply a positive
`max_seqlen_k` for non-paged calls. For paged calls, keep N within 1–6
in both metadata generation and execution, including shape probing and
graph preparation. Callers must use a separate supported execution path
for requests outside this range.

## Recommended PPU integration for high performance

These are recommended integration settings. Validate accuracy and performance
with the actual model on the target device.

### Device and dtype selection

| Device / workload | Recommended API | Q/K | Weights | Logits |
| --- | --- | --- | --- | --- |
| 810E non-paged DSA | `int8_mqa_logits` | INT8 + FP32 KV scales | BF16 | BF16, inferred from weights dtype |
| 810E paged DSA | `int8_paged_mqa_logits` | INT8 + FP32 scales in the fused KV cache | BF16 | BF16, inferred from weights dtype |
| M890 / PPU1.5 non-paged DSA | `fp8_fp4_mqa_logits` | MXFP4 + packed int32 MX scales | BF16 | Fixed BF16 |
| M890 / PPU1.5 paged DSA | `fp8_fp4_paged_mqa_logits` | MXFP4 + int32 MX scales in the fused KV cache | BF16 | Fixed BF16 |
| 810E sparse | `int8_sparse_mqa_logits` / `int8_paged_sparse_mqa_logits` | INT8 + FP32 K scales; Q scales folded into weights | BF16 | Fixed BF16 |
| M890 / PPU1.5 sparse | `fp8_fp4_sparse_mqa_logits` / `fp8_fp4_paged_sparse_mqa_logits` | MXFP4 | BF16 | Fixed BF16 |
| M890 / PPU1.5 AVG | Non-paged / paged `fp8_fp4_*avg_logits` | MXFP4 | None | Fixed BF16 |

Dense INT8 APIs no longer accept `logits_dtype`: callers must supply BF16 weights
to obtain BF16 logits. If Q's INT8 quantization scales must be folded into
weights, perform that multiplication at the reference computation's precision,
then cast the final weights to BF16. Include this rounding in accuracy checks.
FP32 weights produce FP32 logits. Legacy FP8 remains a compatibility path
with fixed FP32 weights and logits.

### Paged DSA/AVG scheduling: pass metadata_extra explicitly

When generating paged metadata, explicitly pass the keyword argument
`metadata_extra=(N, H, D, qk_dtype)`. **D is the logical head dimension for
all formats, including MXFP4. Do not pass packed D // 2.** Metadata generation
and execution must use matching query configurations, page sizes and SM counts.
The tuple can be constructed from runtime configuration before Q exists:

- `N`: future Q's next-token count; fixed to 1 for DSA, and 1–6 for AVG.
- `H`: the actual head count from the support table above.
- `D`: logical head dimension; MXFP4 D128 uses 128, even though its packed
  Q tensor has last dimension 64.
- `qk_dtype`: a `torch.dtype`, interpreted together with the current device
  architecture. It does not describe weights or logits dtype.

**The meaning of `torch.int8` depends on the device.** On M890 (PPU1.5), it
means packed MXFP4, matching the int8 storage container used by the MXFP4
compute APIs and sparse metadata APIs. On 810E (PPU1.0), it means true INT8
arithmetic. M890 does not support true INT8 indexer computation: both
`int8_mqa_logits` and `int8_paged_mqa_logits` explicitly reject calls on M890.
Passing `torch.int8` to metadata on M890 does not enable INT8 computation.

| Device / workload | qk_dtype | metadata_extra for logical D128 | Internal storage D |
| --- | --- | --- | --- |
| 810E INT8 DSA | `torch.int8` | `(1,H,128,torch.int8)` | 128 |
| M890 legacy FP8 DSA | `torch.float8_e4m3fn` | `(1,H,128,torch.float8_e4m3fn)` | 128 |
| M890 MXFP4 DSA | `torch.int8` | `(1,H,128,torch.int8)` | 64 |
| 810E INT8 AVG | `torch.int8` | `(N,H,D,torch.int8)`, H=4/8 | D |
| M890 FP8 AVG | `torch.float8_e4m3fn` | `(N,4,128,torch.float8_e4m3fn)` | 128 |
| M890 MXFP4 AVG (H=4/8) | `torch.int8` | `(N,H,128,torch.int8)` | 64 |

Logical D must be 64 or 128; INT8 AVG requires D128. D32 is rejected.
810E metadata accepts only `torch.int8`. M890 metadata accepts
`torch.int8` or `torch.float8_e4m3fn`; MXFP4 requires logical D128.
Use `torch.int8` for MXFP4, not `torch.float4_e2m1fn_x2` or `torch.uint8`.

```python
# M890 MXFP4: configure metadata before Q exists, using logical D128.
metadata_extra = (1, num_heads, 128, torch.int8)
schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(context_lens, page_kv, deep_gemm.get_num_sms(), indices=indices, metadata_extra=metadata_extra)
```

The library converts logical D to the storage dimension internally before
selecting `split_kv`: M890 MXFP4 uses D // 2, while FP8 and 810E INT8 use D.
Callers must still match the compute workload's N, H, format and logical D;
metadata tensor shape alone does not guarantee a compatible schedule.

The fourth tuple entry must be a `torch.dtype`; integer byte sizes are not
accepted. MXFP4 metadata uses logical D128, while its Q/K tensors use packed
D64.

For dense paged calls, request IDs are optional for weighted FP8 and INT8. Use `indices=None` for AVG.
Paged sparse INT8 instead requires request `indices` in its metadata builder. New MXFP4 paged DSA requires
contiguous int32 `indices[Q]`; pass the same indices to the compute API.
Use `fp8_paged_mqa_avg_logits` for ordinary FP8 paged AVG;
`fp8_fp4_paged_mqa_avg_logits` accepts MXFP4 only.

`metadata_extra` controls PPU tile and resource configuration selection and
is mandatory for every paged DSA/AVG metadata call on PPU0010/PPU0015.
The library rejects missing hints instead of silently selecting a potentially
severely slower compatibility schedule. Supplying `indices` does not remove
this requirement. Pass the tuple by keyword: the fourth positional argument
belongs to indices. The hint does not quantize inputs or convert their dtypes.
Sparse paged APIs use the separate `get_paged_sparse_mqa_logits_metadata`,
which has no metadata_extra argument.

### Non-paged: use compressed logits to reduce memory usage

For dense INT8 and legacy FP8, explicitly pass a positive `max_seqlen_k` to enable
compressed logits. New MXFP4 DSA and all non-paged AVG APIs already require
a positive value. Supply an upper bound covering every query's valid window:

```text
max_seqlen_k >= max_i(ke[i] - ks[i]), and max_seqlen_k > 0
```

For integration, derive this bound from the runtime maximum model length
and the KV sequence compression ratio, rather than from the total number of
KV tokens concatenated across requests:

```python
# Both values are host-side runtime configuration, available before Q exists.
# Exact division is sufficient when runtime_max_model_len is divisible by the ratio.
max_seqlen_k = (runtime_max_model_len + kv_compress_ratio - 1) // kv_compress_ratio
```

This is `runtime_max_model_len / kv_compress_ratio`, rounded up when needed.
`kv_compress_ratio` describes compression along the KV sequence axis, not
FP4 bit packing or the Q/K head dimension; use 1 for an uncompressed KV
sequence. The resulting bound must use the same KV-position units as
`ks` and `ke`. Account for any additional runtime positions or special KV
entries if they can make a valid window exceed this bound. Pass this positive
bound to every non-paged API requiring `max_seqlen_k`; legacy FP8/INT8 can
use the same convention to enable compressed logits. The bound determines
output capacity, while each row's `ke-ks` determines its valid length.

The output changes from global columns `[Q,K]` to relative window columns
`[Q,max_seqlen_k]`. When valid windows are substantially shorter than the
total KV length, this reduces logits allocation and the range scanned by
downstream top-k. Actual allocation still includes row-stride alignment.
BF16 logits also use half the per-element storage of FP32. Compressed mode
alone does not guarantee substantial memory savings when windows are not
shorter than the full context.

Top-k must mask invalid columns using each row's `ke-ks`; do not rely on
zero or negative-infinity initialization. For non-paged output, convert a
relative column `j` to the global KV index using `ks[i]+j`. Sparse, paged or
gathered candidates require their respective slot/page mappings; do not
apply that formula directly to those layouts. Use a PPU top-k implementation with BF16 and appropriate masking support,
such as PPU DeepSelect when available. A valid-length prefix is sufficient
only when all valid candidates form a contiguous prefix; sparse candidate
slots may require an explicit mask or compaction before top-k. DeepGemm does not run top-k
internally.

To avoid synchronization in the decode hot path, use a window upper bound
already known to the caller. Avoid computing it through a GPU reduction
followed by `.item()` on every call. PPU1.5 `get_mqa_logits_metadata`
currently returns None and provides no scheduling speedup. Paged metadata
must still be generated correctly for the current contexts and scheduling
configuration.

For FP8, dump/replay generates fresh inputs. Non-paged dumps record compressed
mode. Ungrouped paged dumps record output capacity and summarize lengths for
large batches. FP8 paged AVG dumps include `unscaled_kv:1` for plain E4M3 pages.

## Grouped paged DSA dump and replay

Outside CUDA Graph capture, `PPU_LIB_SHOW_PARAMS=1` emits a replayable
`PagedMqaLogits` case using the public `next_n=1` and flattened query count.
The UT fields describe flattened query rows and their request grouping:

- `is_varlen:1` selects grouped replay with `batch_size=Q`.
- `varlen_indices` contains one request ID per query. Dump normalizes
  consecutive request runs to dense IDs starting at zero, preserving run
  boundaries without preserving the original numeric labels. Replay shares
  the page mapping within each run.
- `context_lens` records the exact length of every query, including zero and
  nonmonotonic lengths. MXFP4 requires each request's maximum in its last row.
  Grouped dumps retain the complete list for Q>64 too.
- `distribution` contains one base context per request, using the first
  query's length. A UT without `context_lens` expands base+j for query j of
  that request. When both fields exist, `context_lens` takes precedence.
- Grouped MXFP4 dumps include `pool_pages` and `block_table_cols`. These
  optional fields restore the visible KV pool size and logical table width
  for replay. Older dumps allocate pages per request and use the
  longest live context for the table width. Replay generates new page IDs
  and can reuse pages across requests. It does not reproduce physical page
  placement or cache locality.

Replay accepts dense consecutive request runs.
The compute API also supports arbitrary labels and nonconsecutive occurrences;
dump represents those occurrences as separate normalized runs. Parameter
readback is a debugging operation and is skipped during Graph capture and
compile-only warm-up; annotations from those modes contain only shape fields.

For example, this case includes ragged runs and nonmonotonic per-row contexts:

```bash
PPU_LIB_SHOW_PARAMS=1 python tests/run_deep_gemm.py --format \
  'PagedMqaLogits,data_type:fp4,batch_size:6,next_n:1,num_heads:32,head_dim:128,page_kv:64,max_context_len:1024,is_varlen:1,varlen_indices:[0,0,0,1,2,2],context_lens:[512,257,513,0,128,129]'
```

Pass the emitted `--format` value back to `tests/run_deep_gemm.py` for replay.
These are UT/replay fields; the compute API continues to take GPU `indices`
and `context_lens` tensors. UTs without varlen fields retain legacy metadata.
In `tests/test_attention.py`, `test_paged_mqa_logits_loop` exercises grouped
FP8 Graph replay. For MXFP4, see `test_paged_fp4_varlen_metadata_scan` and
`test_paged_fp4_varlen_replay`.
