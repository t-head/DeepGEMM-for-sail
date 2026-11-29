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
The common factory selects BF16, channelwise or blockwise storage; transport
and quantization workspace classes are implementation details of `gemm_comm`.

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
The existing per-precision C++ heuristic headers own plans; Python only caches
them and constructs the required communication resources. Explicit tile
configurations retain precedence for BF16 and already-quantized FP8.
BF16-input FP8 selects its fixed-shape configuration automatically.

BF16 starts with native GEMM geometry and selects three implementation families:

1. Exchange narrow weights and outputs when their estimated traffic is at least
   one quarter smaller than activation traffic, the GEMM fills most of a CU wave,
   and the exchange does not add a math wave.
2. For bounded small payloads, search resident peer/GEMM tiles. Candidates must
   fit the complete cooperative grid, register budget, shared memory and
   producer packet alignment. The score accounts for CU waves, padded math,
   repeated input traffic, and the same copy/publication cost used to choose
   producers. Narrow persistent consumers must fit both activation phases and
   weights in LLC. The activation shard is bounded by half of the device LLC.
   Single-wave kernels aggregate producer grants; persistent grids publish
   per-producer grants. There is no exact-M tail exception.
3. Otherwise stream CE chunks into the readiness-aware GEMM. Chunk granularity
   follows payload bytes and column coverage. Only a compact compute grid
   can coarsen publication into two balanced transfers. A finer column grid
   must fit together in the native input and register budget; otherwise keep
   its native geometry. Compact one- or two-row owner tails use strided views
   with the native warp count. Vector output requires aligned storage and scratch.

Channelwise and blockwise FP8 retain three implementation families: inline peer
quantization, packet CE, and native-layout CE. Their selectors use shard size,
tile coverage, pipeline depth, quantization layout and actual CU resources.
Channelwise finalization has two branches: a peer plan refines its compute box
and returns; a CE packet plan refines packet layout and pipeline once. Blockwise
producer-wave admission uses complete CU-wave coverage rather than an exact N value.
For bounded K, native-layout CE is compared by padded-wave and pipeline cost,
including scale-publication amortization. Single-window aligned shards retain
peer reuse. A whole-source CE grant is acquired once per compute CTA and remains
valid until that consumer retires; constant-stride descriptors do not require a
whole-AllGather wait.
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

Configuration names follow the same roles in both directions:
`GemmCommTileConfig` is the shared GEMM geometry; `Bf16GemmRSConfig` /
`Bf16GemmAGConfig` and `Fp8GemmRSConfig` / `Fp8GemmAGConfig` describe
operation configurations. `LaunchPlan` is reserved for compiled launch state.

The native API mirrors ReduceScatter: BF16, FP8 channelwise and FP8 blockwise
have one configuration query and one complete execution entry each. A retained
native workspace owns the selected execution plan and transport lifetime.
Quantization, packet preparation, CE event ordering and reader retirement are
internal steps; callers do not invoke or sequence those stages. Workspace
allocation and collective initialization remain outside the timed operation.
The execution entry creates and retains native state during warm-up. Transport
classes, native workspace constructors and priming methods are not Python APIs.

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

The factories select among three implementation families:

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

Selection uses shard size, payload bytes, tile geometry and resource limits.
The BF16-input factory paths use device peer transport, without a PCCL payload
collective. Both precisions share input validation and three workspace creation
sites: peer, packet CE and native CE. The mode-specific selectors return a plan
without allocating device resources; geometry tuning and transport construction
are kept separate.

For blockwise inline native math, a wider M tile replaces three short row
tiles with two when its estimated work across CU waves does not increase.
This reuses the inline producer protocol and removes a separate narrow
prefill CE dispatch. The rule uses the existing tile shape and CU budget;
it does not dispatch by model name or an exact M value.

The inline peer workspace uses a named quantization producer: `peer` assigns
dedicated producer CTAs, while `packed` combines packing with the compute grid.
The factories select the producer; explicit workspaces default to `peer`.
Producer CTA counts, chunk rows and split-K parts are independent geometry
parameters. Explicit packet/native workspace classes retain validation controls.

Packet and native workspaces now execute only the CE overlap protocols selected
by the factories. A packet workspace requires `_ce_chunk_rows`; packing always
prepares its transfer epoch. The retired `_bf16_carrier`, `_ce_fused_prepare`,
`_pack_blocks`, `_native_scales`, `_packet_split_k` and `_cw_activation_columns`
arguments have been removed. Native CE always uses the readiness-aware GEMM
consumer and no longer accepts `_overlap_native`. Standalone serial controls
belong in benchmark code; these workspaces cannot select PCCL or a serial GEMM.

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

This workspace mode accepts already-quantized activations. Its default `ce`
backend transfers activation and scale chunks while a readiness-aware GEMM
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

## Validation and performance comparisons

Use one test entry for correctness and complete-operation timing. Run TP2,
TP4 and TP8 sequentially on an idle PPU0015 node:

```bash
python tests/checkin/run_checkin.py --suite ZW-M890P-GemmAG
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
