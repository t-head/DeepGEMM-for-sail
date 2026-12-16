# AllGather + QKV GEMM on PPU0015

This single-host operation gathers equal row shards of activations and computes
one column-parallel projection per rank. `M` is the global row count, `K` is the
input width, and `N` is the output width local to each rank. Output is BF16.

One FP8 execution interface accepts BF16 or already-quantized activations.
The common workspace factory includes activation quantization by default;
set `quantize=False` for already-quantized inputs.

The top-level API mirrors ReduceScatter with four names:
`GemmAllGatherWorkspace`, `get_workspace_for_all_gather_gemm`,
`bf16_all_gather_gemm_nt` and `fp8_all_gather_gemm_nt`.
The common factory creates a `GemmAllGatherWorkspace` for BF16, channelwise
or blockwise execution. Its C++ context owns the plan and configuration cache.

## BF16 input

All ranks set their current device and use the same initialized TP process group,
geometry and collective call order. Workspace creation maps symmetric peer
memory once; subsequent optimized calls use peer stores or Copy Engine (CE)
transfers. The group is needed for initialization and lifecycle operations.
The caller supplies this group, as for ReduceScatter. CE streams use an HGGC
runtime export-table extension; no PCCL library is loaded by this adapter.
On TP8, the first CE operation privately warms and retains a tiny transport
Graph for SDK2.2 queue progress. It runs before the operation and user capture,
is skipped in compile-only mode, and is released by `close()`. This is workspace
initialization, with no extra public operation or transfer-stage API.

```python
import deep_gemm

# a: [M / TP, K], b: [N, K], out: [M, N], all contiguous BF16.
workspace = deep_gemm.get_workspace_for_all_gather_gemm(
    group, num_max_rows=65536, k=K, backend="auto")
deep_gemm.bf16_all_gather_gemm_nt(a, b, out, workspace=workspace)
```

BF16 automatic dispatch uses resident communication/GEMM kernels for suitable
small problems. Larger problems use CE transfers with a readiness-aware GEMM
consumer, or overlap local computation with peer transport. Some narrow
projections exchange weights and outputs to reduce traffic. Generic and partial
row tiles use these optimized paths as well. A cold capture of an unprepared
plan raises a warm-up error.

All CE plans use the same prepare/transfer/consume/retire executor. Tile and
chunk selection cannot introduce a separate completion sequence; compile-only
preparation uses that executor as well.

The automatic BF16 path does not call PCCL AllGather for activation payloads.
Explicit `ce`, `configs` and `chunk_rows` controls remain available for validation.
A positive `compute_sms` limits the consumer grid; it does not reserve physical
compute units.

### Dispatch maintenance

Automatic dispatch does not consult an exact `(TP, M, N, K)` table or model name.
The C++ entry points `select_gemm_ag_config` and `select_gemm_rs_config` in
`csrc/jit_kernels/heuristics/gemm_comm.hpp` dispatch to the per-precision
heuristics. Both use `GemmCommKind` and `GemmCommShape`. Explicit tiles take
precedence for BF16 and prequantized FP8. With BF16 inputs and FP8 weights,
the workspace selects the fixed-shape configuration at construction.

BF16 queries the native GEMM tile once. An explicit tile goes directly to CE
validation. Automatic selection considers three families in this order.

1. Exchange weights and outputs for narrow projections when the current input
   and weights exceed LLC, exchanging them at least halves peer traffic, and
   the rank-major grid covers at least 80% of a CU wave.
2. Derive the CE tile and publication window from native geometry. Compact
   padded tiles only within the register and shared-memory budget. This plan
   can execute directly, and supplies the reference geometry for the resident
   search.
3. For bounded, packet-aligned activation shards, evaluate resident peer
   producers. Rank candidates by padded work, CU coverage, operand traffic
   and publication cost. The cooperative grid uses at most one CTA per CU.
   A grid spanning multiple math waves or more than 1024 global rows uses the
   persistent schedule. Tiny split-K tiles reserve separate producer CTAs
   and one completion counter per column tile. A partial M tile uses the
   same column stride as a full tile. If the 32 counters before the reader
   grants cannot hold all column tiles, selection continues with regular tiles.
   The launcher checks the selected grid's residency once compiled. It never
   recompiles a different schedule or changes transport based on occupancy.

Both FP8 modes first check whether the row count or CU budget requires
native-layout CE. Otherwise they refine the native compute tile, choose a
transport, and compare the resulting producer and compute budgets.

- Channelwise compares quantization rounds with peer startup cost. A bounded
  warp search may recover a peer schedule for a packet candidate. A peer
  schedule that gives up too much pipeline depth retains the native CE tile.
- Blockwise chooses between peer producers, aligned scale packets and native
  CE. The final comparison uses the original native tile and counts only
  resident CUs toward the producer budget. Partial owners keep native traversal
  when they have no complete local tile.

The shared FP8 resource model owns the quantization and CE byte windows and the
execution-group utilization cost. These are conservative cost-model parameters,
not model dimensions or hard hardware capacities.
Decode peer plans budget producers and math in the same CU wave. A larger K
input slice is considered only when it removes an extra quantization row round;
one-round producers retain their existing input box.

FP8 kernel configuration separates the transport layout, inline quantization
producer, producer CTA count, communication chunk rows and split-K parts.
Protocols use named enum values internally; CTA counts and row counts never
encode transport IDs. The shared launcher derives capabilities once, while
channelwise and blockwise construct their native arguments in their own host
implementation headers. Device code receives explicit CE and bulk-scale flags.

### Context and cache lifetime

Both directions expose a workspace factory, a BF16 operation and an FP8
operation covering both scale layouts. Each workspace owns a C++ context.
`GemmRSContext` and `GemmAGContext` share `GemmCommContext` for device, rank,
world size, row capacity and a private `GemmCommConfigCache`. The common key
contains precision, M, N, K, TP and the current CU budget.

AG also keys explicit tiles, chunk size and activation scale strides. The
cache holds the typed operation and its transport resources. Aligned and
unaligned BF16 outputs share the allocation and warm their epilogues
independently. Narrow projections with the same N reuse weight and output
buffers across M. RS stores the selected tile and warp K and reuses the
capacity-based workspace. The JIT kernel cache is separate.

Python owns symmetric allocations, rendezvous and collective reset and close.
C++ requests storage on a cache miss and orders quantization, transfers, GEMM
and reader retirement. A hit does not reconstruct a plan from a Python
dictionary. Each direction provides a private configuration query for tests
and diagnostics. No query is needed before a normal launch.

Readiness and reader epochs belong to their workspace. Geometry tuning must not
change the completion protocol or create a second executor. Do not add exact-M
exceptions or model-specific dispatch to address performance regressions.
Validate powers of two and neighboring partial tiles, retained Graphs, and full
operation timing against the unchanged baseline when changing a resource rule.

## BF16 input with fused FP8 quantization

```python
# a: contiguous BF16 [M / TP, K].
# qb: contiguous float8_e4m3fn [N, K].
# sb: contiguous float32 weight scales (see below).
# out: contiguous BF16 [M, N].
workspace = deep_gemm.get_workspace_for_all_gather_gemm(
    group, M, K, mode="channelwise", n=N)
deep_gemm.fp8_all_gather_gemm_nt(a, (qb, sb), out, workspace=workspace)

# For blockwise weights, create a separate workspace instead:
# workspace = deep_gemm.get_workspace_for_all_gather_gemm(
#     group, M, K, mode="blockwise", n=N)
```

Channelwise weights use scales `[N, 1]`; blockwise weights use
`[ceil(N / 128), K / 128]`. The operation quantizes finite BF16 activations
per row for channelwise, or per row and 128-column group for blockwise.
It transfers FP8 codes and FP32 scales and applies the local FP8 projection.

The workspace selects among three implementation families.

- Peer producers quantize and publish activations in the GEMM kernel, using
  dedicated producer CTAs and readiness flags before remote consumption.
  Suitable blockwise shards use native GEMM math with this producer protocol.
- Packet producers combine FP8 codes and scales into one payload. CE streams
  transfer row chunks while GEMM consumes ready chunks. Packing also prepares
  the transfer epoch. Rank packets use complete GEMM tiles per chunk. A long
  blockwise owner may retain one predicated final math tile; its complete code
  and scale planes transfer together as one owner packet.
- Native-layout CE producers write FP8 activation and scale planes directly.
  GEMM waits on the relevant transfer chunks. This also handles shards larger
  than the packet workspace limit.

Both FP8 modes use `get_workspace_for_all_gather_gemm`. With BF16 activations,
pass the fixed global M, local N and K once. C++ selects the plan using shard
size, payload bytes, tile geometry and resource limits. The workspace allocates
the corresponding peer buffers, counters and CE resources. Producer counts,
chunk sizes and split-K partitions are internal. Reuse the workspace for calls
of that shape and create a new one if M, N or K changes.

For blockwise inline native math, a wider M tile replaces three short row
tiles with two when its estimated work across CU waves does not increase.
This reuses the inline producer protocol and removes a separate narrow
prefill CE dispatch. The rule uses the existing tile shape and CU budget;
it does not dispatch by model name or an exact M value.

## Already-quantized FP8 input

```python
# qa: [M / TP, K], qb: [N, K], both float8_e4m3fn.
# sa: [M / TP, K / 128], sb: [ceil(N / 128), K / 128], both float32.
workspace = deep_gemm.get_workspace_for_all_gather_gemm(
    group, num_max_rows=65536, k=K, mode="blockwise", quantize=False)
deep_gemm.fp8_all_gather_gemm_nt(
    (qa, sa), (qb, sb), out, workspace=workspace)
# Channelwise: mode="channelwise", sa:[M / TP, 1], sb:[N, 1].
```

This workspace mode accepts already-quantized activations. The default
`backend="auto"` uses CE to transfer activation and scale chunks while GEMM
consumes them. The same factory with `quantize=True` additionally selects and
fuses activation quantization. Transport classes and validation overrides are
private implementation details.

Collectively reset reusable workspaces before 2**31 calls.
CE uses full-width logical epochs with modular wire readiness.

## Shapes, streams and lifetime

- TP is 2, 4 or 8. Each rank supplies the same positive row count: M must be
  divisible by TP. Unequal or empty shards are unsupported. M need not be a
  power of two or a multiple of the compute tile height.
- Local N must be positive and even. BF16 requires K divisible by 64; the
  already-quantized FP8 API requires K divisible by 128. The BF16-input FP8
  factories require K divisible by 512 and at most 8192.
- General workspaces have fixed global-row capacity (`num_max_rows`). M16384
  is not an API ceiling; the benchmark also includes M32768 and M65536.
  Capacity is bounded by device memory and int32 readiness indexing. The
  BF16-input FP8 factories prepare one fixed M/N/K. Packet workspaces support
  at most 32768 rows per rank; the factories use native CE above that limit.
- Activations and weights are contiguous. Already-quantized activation scales
  may have positive padded strides; weight scales are contiguous. Output must
  not alias operands, and operands must not alias local or peer workspace
  buffers. The generic BF16 paired-store path requires a 4-byte-aligned output
  pointer; ordinary contiguous allocations satisfy this requirement.
- BF16-input FP8 packet CE requires an activation address aligned to 8 bytes
  for channelwise or 16 bytes for blockwise. Already-quantized FP8 CE requires
  an even byte storage offset because transport views the codes as BF16 pairs.
  A contiguous offset view may violate these requirements; `.contiguous()`
  does not realign an already-contiguous tensor. Use a fresh aligned allocation
  or `.clone()` when realignment is needed.
- Explicit tile `configs` apply to BF16 and already-quantized FP8 calls.
  BF16-input FP8 workspaces select their fixed-shape configuration automatically;
  their factory takes no tile override and execution rejects non-None `configs`.
- Serialize calls and Graph replays on one caller stream. Operand producers
  must precede the call on that stream. Independent concurrent streams need
  separate workspaces. Keep operands and outputs alive until their work and
  captured Graphs retire.
- Create workspaces collectively before capture. Warm every used shape, scale
  stride and explicit configuration outside capture. Recreate a workspace to
  exceed its capacity. Do not create, reset or close it inside capture.
- After retiring outstanding work and releasing captured Graphs, call
  `workspace.close()` collectively. Close is idempotent. Closed workspaces
  cannot be reused. All public workspaces expose collective `reset_state()` for reuse
  with retained Graphs. Internal layouts and native handles are not public attributes.

Workspace close releases owned CE streams and queues after outstanding readers retire.

## Build and JIT

Feature commits retain native PPU API, header and compiler names. Run CUDA
compatibility preprocessing only in a separate validation worktree; never
commit its converted files back to the feature branch. For example:

```bash
git worktree add --detach /root/lfwang/Projects/t-head/worktrees/DeepGEMM-for-sail-ag-validation HEAD
cd /root/lfwang/Projects/t-head/worktrees/DeepGEMM-for-sail-ag-validation
python3 /root/lfwang/Projects/flytiger/cudafy-for-sail/cudafy.py deepgemm .
```

Initialize and prepare the pinned ACTLIZE dependencies in that validation
worktree as required by the selected SDK/framework. Keep SDK compatibility
adjustments and generated assets there as uncommitted validation changes.
Native PPU builds use the feature source directly with matching native
framework headers.

Use the repository's PPU0015 SDK and ACTLIZE dependencies. The measured runtime
uses SDK 2.2.0, ACTLIZE 1.0, Python 3.12 and PPU Torch 2.11. The C++ transport
creates and owns CE streams through the HGGC runtime already linked by the
extension. Python handles collective workspace allocation and initialization.

```bash
python3 setup.py build --build-base build/ag
```

Use the actual build/lib path printed by setup.py and put that directory on
`PYTHONPATH`. Keep generated build products in the validation worktree.

## Profiling and replay

Set `PPU_LIB_SHOW_PARAMS=1` to export one `[DeepGemm] --format=AllGatherGemm,...`
record per host launch. Set `show_log=1` to inspect the selected route, tile
and launch resources. `PPU_LIB_PERF_INSTRUMENT=1` enables the HGTX range
around the complete operation. A captured Graph emits records at capture time.

Copy the value after `--format=` from one rank and use the recorded TP size.

```bash
torchrun --standalone --nproc-per-node=4 tests/run_deep_gemm.py --format \
  'AllGatherGemm,data_type:bf16,quant_type:non_quantized,m:12,n:256,k:512,tp:4,rank:0'
python tests/checkin/run_checkin.py --caselist ag.list --phase all
```

For a caselist, store one format value per line. Check-in groups records by TP
and runs distributed compilation followed by accuracy checks. Replay generates
fresh contiguous inputs and rebuilds the workspace on every rank. It applies
explicit caller settings and recomputes automatic plans. The logged `route`
is diagnostic. FP8 `quantize:1` means BF16 input and `quantize:0` means FP8
codes with scales. Offsets, padded scale strides, epochs and Graph history
are covered separately by the correctness suite.

## Validation and performance comparisons

Use one test entry for correctness and complete-operation timing. Run TP2,
TP4 and TP8 sequentially on an idle PPU0015 node. The optional compile phase
uses distributed smoke cases and checks that output and counters stay unchanged.
The run phase also works with an empty JIT cache.

```bash
python tests/checkin/run_checkin.py --suite ZW-M890P-GemmAG --phase compile
python tests/checkin/run_checkin.py --suite ZW-M890P-GemmAG --phase run
torchrun --standalone --nproc-per-node=8 tests/test_all_gather_gemm.py --output results/checks.json
torchrun --standalone --nproc-per-node=8 tests/test_all_gather_gemm.py --precision blockwise --output results/blockwise.json
torchrun --standalone --nproc-per-node=2 tests/test_all_gather_gemm.py --benchmark --ms 256 512 1024 2048 --n 6944 --k 4096 --output results/performance.json
```

`--precision` selects bf16/channelwise/blockwise/all; correctness is the default.
The shared checks cover changing inputs/weights, rank skew, retained Graphs,
source/output canaries, reader retirement, counter wrap, invalid aliases,
compile-only output preservation and strided FP8 scales. BF16 also checks mixed
shapes, reset with retained Graphs, nonaligned source views and cold capture.
FP8 exercises peer, packet CE and native CE, including imbalanced readers.
These feature checks target PPU0015; they do not establish ZW-810E support.

Current BF16-input performance tables use complete operations:

| Precision | Serial baseline | Optimized operation |
| --- | --- | --- |
| BF16 | BF16 PCCL AllGather → `torch.mm` | Automatic peer/CE AllGather + BF16 GEMM |
| FP8 channelwise | BF16 PCCL AllGather → SGLang channelwise quantization → default `deep_gemm.fp8_gemm_nt` | Local BF16 quantization + FP8 peer transport + readiness-aware GEMM |
| FP8 blockwise | BF16 PCCL AllGather → SGLang blockwise quantization → default `deep_gemm.fp8_gemm_nt` | Local BF16 quantization + FP8 peer transport + readiness-aware GEMM |

Speedup is complete serial time divided by complete optimized time. Include
quantization, all transfers, scale/layout preparation, stream joins and reader
retirement in the applicable operation. Compare measurements from the same
round with matching inputs, weights, capture/replay counts and CU budget. Use
max-rank time for each sample and preserve raw samples and correctness checks.
Older benchmarks that select the fastest of several serial GEMMs, and the
already-quantized FP8 benchmark, use different comparison scopes; keep their
results labeled separately. Automatic selection does not guarantee complete
communication hiding or a minimum speedup at every geometry.
