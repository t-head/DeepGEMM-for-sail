# AllGather + GEMM on PPU0015

This single-host operation gathers equal row shards for a column-parallel QKV
projection or a row-parallel input gradient. `M` is the global row count, `K` is the
input width, and `N` is the output width local to each rank. Output is BF16.

All execution functions take `(lhs, rhs, out, *, workspace)` and return
`None`. Choose the workspace geometry from the activation representation.

| Activation | Workspace arguments after `group` | Reuse |
| --- | --- | --- |
| BF16 with BF16 weights | `num_max_rows, k` | M up to capacity, N from weights |
| FP8 with FP32 scales | `num_max_rows, k, mode=mode` | M up to capacity, N from weights |
| BF16 with FP8 weights | `mode=mode, fixed_shape=(M, N, K)` | Exact global M, local N and K |

For FP8 weights, choose `mode="channelwise"` or `mode="blockwise"`.
The activation representation determines whether the operation quantizes.
Fixed shapes reserve the matching wire format before the first call.

The top-level API exports
`GemmAllGatherWorkspace`, `get_workspace_for_all_gather_gemm`,
`bf16_all_gather_gemm_nt`, `bf16_all_gather_gemm_nn` and `fp8_all_gather_gemm_nt`.
The common factory creates a `GemmAllGatherWorkspace` for BF16, channelwise
or blockwise execution. Its C++ context owns the plan and configuration cache.

## BF16 input

All ranks set their current device and use the same initialized TP process group,
geometry and collective call order. Every rank checks the same configuration
before any symmetric-memory rendezvous, including mode, geometry, CU budget
and internal replay options. Scale strides may vary locally. Complete the
collective warm-up of each shape before capture. The optimized path uses peer
stores or asynchronous copies (the CE path) for payload movement. The process
group still coordinates workspace setup and plan checks.

```python
import deep_gemm

# a: [M / TP, K], b: [N, K], out: [M, N], all contiguous BF16.
workspace = deep_gemm.get_workspace_for_all_gather_gemm(
    group, num_max_rows=65536, k=K)
deep_gemm.bf16_all_gather_gemm_nt(a, b, out, workspace=workspace)
```

For row-parallel input gradients, pass contiguous BF16 `dy[M/TP,K]` and
`w[K,N]` to `deep_gemm.bf16_all_gather_gemm_nn(dy, w, dx, workspace=workspace)`.
Each rank writes `dx[M,N] = AllGather(dy) @ w` using its local output width N.
The kernel reads W directly. NT and NN can reuse the same BF16 workspace
sequentially. Use the same layout on all ranks and warm each layout and
shape before Graph capture. FP8 supports NT only.

BF16 automatic dispatch uses resident communication/GEMM kernels for suitable
small problems. Larger problems use CE transfers with a readiness-aware GEMM
consumer, or overlap local computation with peer transport. Some narrow NT
projections exchange weights and outputs to reduce traffic. Generic and partial
row tiles use these optimized paths as well. A cold capture of an unprepared
plan raises a warm-up error.

All CE plans use the same prepare/transfer/consume/retire executor. Tile and
chunk selection cannot introduce a separate completion sequence; compile-only
preparation uses that executor as well.

The automatic BF16 path does not call PCCL AllGather for activation payloads.
Backend, tile, chunk and CU overrides are private replay and test controls.

### Asynchronous copy streams

BF16 allocates its activation copy buffer after ranks agree on the first
plan that needs it. Resident and weight-exchange plans keep their own
storage without allocating this buffer.

Each transport uses a fixed pool of 16 nonblocking streams created with
`hggcStreamCreateWithFlags`. Each rank slot gets an equal share, giving
each peer up to 8, 4 or 2 streams at TP2, TP4 or TP8. Short shards use
at most two streams per peer. More streams join only when there are at
least four chunks per stream. HGGC schedules `hgMemcpyAsync` transfers
without explicit channel hints. The CE label describes the copy path and
does not imply a particular physical engine or die.

All ranks check the public device property `asyncEngineCount` when they
agree on the workspace configuration. If any rank reports zero, automatic
dispatch uses an existing peer implementation within its shape and resource
limits. Plans that require asynchronous copies fail before transfer.

Each chunk is submitted to all peers before the next chunk. Each stream
publishes readiness after its payload. Events synchronize the
copy streams with the caller during eager execution and Graph replay. All
ranks must agree on the tile and transfer protocol.

#### TP8 CE priming

On TP8, `_AGBuffer._initialize_transport()` runs once per CE transport,
outside user capture. It issues three small transfers, captures one transfer
in a private Graph and replays it once. The workspace retains that Graph and
its BF16 source (at most two rows per rank) until `close()`. Compile-only
preparation skips this step.

We retain both objects for steady-state performance of the first user Graph.
All four variants passed the correctness checks without hangs. The experiment
does not establish an SDK defect.

On eight ZW-M890P devices with SDK 2.2.0-663c22, driver 2.3.0-r95ae4 and
PyTorch 2.11.0, we ran Step-5-Preview BF16 with global M = 16384, local
N = 1928 and K = 4096 first in each fresh process group. All variants ran
three ordinary eager calls before capturing two user Graphs (G1 and G2)
on the same capture stream, each containing one AllGather GEMM.

| TP8 CE initialization | First eager | G1 capture | G1 first replay | G1 steady | G2 steady | G1 after reset | G1 steady vs D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A. No extra CE warm-up | 23596.93 | 3238.42 | 2789.82 | 891.42 | 810.70 | 889.35 | +9.69% |
| B. Three small CE transfers | 33649.12 | 3329.57 | 2839.59 | 890.01 | 809.69 | 889.70 | +9.52% |
| C. B + capture and replay, then release Graph and input | 36707.30 | 2869.75 | 1117.75 | 897.25 | 810.03 | 897.39 | +10.41% |
| D. B + capture and replay, retain both until close | 36799.66 | 2792.55 | 2899.44 | 812.66 | 811.82 | 812.27 | Reference |

Times are in µs. The first eager call includes transport initialization.
Eager and capture times use synchronized host clocks. Replay times use device
events. For steady state, we measured 15 batches of 20 replays after three
initial replays and used the slowest rank per batch. We report the median
of the per-run medians over four fresh TP8 process groups per variant, with
rotating launch order and a warm JIT cache. The reset column measures G1
again after `reset_state()` using five batches.

Keeping both objects added 13.20 ms to the first eager call versus A and
saved 78.76 µs per steady G1 replay on this shape. G2 times were similar.
The effect varies by workload. Across eight BF16 and FP8 cases per setup,
skipping priming increased geometric mean G1 time by 4.95% on the same
capture stream and 6.94% in a separate test with distinct capture streams
and eight calls in G2.

Before removing priming on a new SDK, repeat the comparison from fresh TP8
processes. Check changed inputs, serialized cross-stream replay, retained
Graphs and replay after reset. Remove it when these checks pass and the
unprimed path stays within 3% of the retained path for steady replay of
both user Graphs across the tested workloads.

### Dispatch maintenance

Automatic dispatch does not consult an exact `(TP, M, N, K)` table or model name.
The C++ entry points `select_gemm_ag_config` and `select_gemm_rs_config` in
`csrc/jit_kernels/heuristics/gemm_comm.hpp` dispatch to the per-precision
heuristics. Both use `GemmCommKind` and `GemmCommShape`. Explicit tiles take
precedence for BF16 and prequantized FP8. With BF16 inputs and FP8 weights,
the workspace selects the fixed-shape configuration at construction.

BF16 starts with the dense selector for the requested layout. If a dense
NN refinement would make a tile span ranks, the planner keeps the initial
candidate when it fits whole rank shards. AllGather can also fold one tail
row per rank. NT and NN then share the communication-specific refinements.
On a full M890P, NN can reuse a dense tile if it reduces the number of
waves. Within one wave, the new tile must use more CUs and read fewer
input elements per block for each K column. This final comparison applies
to packet-aligned ReduceScatter shards and CE AllGather plans where the
new tile divides each rank's rows. The communication route stays the same.
Both layouts require BK to be 32 or a multiple of 64. NN also requires
this alignment for BN. The planner skips incompatible candidates and
validates explicit replay tiles as supplied.

For AllGather, weight exchange and tiny split-K kernels require NT.
Automatic selection considers three families in this order.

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
  For long K, a complete local panel can start a compute wave before remote
  panels arrive. The selector accepts it when enough local column tiles are
  available and estimated padded work stays within the original budget.
  With native long-K accumulation, a split-K warp can process two K64
  atoms per stage when the shared-memory budget allows it. Within one
  compute wave, a taller tile can increase weight reuse without padding M.
  For narrow outputs with enough rows per rank, CE batches pairs of
  complete panels and uses a square consumer tile.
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

### Channelwise accumulation on M890P

Set `DG_FP8_CHANNELWISE_PROMOTION=1` before starting every rank to enable
segmented FP32 accumulation. The default (`0`) uses native FP8 MMA
accumulation. The setting is read once per process. Use the same value
on every rank and restart the processes to change it.

With promotion enabled, Channelwise Dense, AllGather (both input forms),
ReduceScatter and the first V41f QKV projection fold 512-element partial
sums into FP32 for local K > 4096. ReduceScatter uses the K of each
rank's input shard. Automatic tile selection budgets for the extra
accumulator only when enabled.

Both AllGather input forms use the same warp register check. The tile
selector also estimates how much input loading can overlap accumulation.
A tile that fits in registers can still lose throughput to that dependency.
Split-K stage sizing uses the grid and the shared-memory budget.

Shorter dots, the second V41f projection, batched GEMM and Blockwise keep
their existing accumulation. Long activation rows use paired quantization
warps independently of the accumulator policy.

Long dot products with heavy cancellation can lose precision. In the M890P
dynamic-scale stress case at K=7168, native accumulation gives 258 and the
dequantized FP32 reference gives 252. The Channelwise test reports this error
as `cancellation_relative` and checks the fused result against standalone Dense.
For this input the native result matches the BF16 output from ca9dd63,
but its 2.38% relative error exceeds the 0.5% FP32 tolerance. The test
checks every native output against that recorded value. With promotion
enabled it applies the original FP32 reference check.

### Context and cache lifetime

Both directions expose a workspace factory, a BF16 operation and an FP8
operation covering both scale layouts. Each workspace owns a C++ context.
`GemmRSContext` and `GemmAGContext` share `GemmCommContext` for device, rank,
world size, row capacity and a private `GemmCommConfigCache`. The common key
contains precision, M, N, K, TP and the current CU budget.

The API layer validates operands, infers shapes and dispatches. The
heuristic chooses the transport, tile, chunk size and compute budget.
On a cache miss, ranks compare the selected plan before allocating its
symmetric buffers. This catches differences in local tuning tables even
when the workspace arguments match. FP8 plans cache validated geometry,
protocol and layout. Cache hits perform no plan exchange. Each call still
checks the actual tensor pointers, alignment and strides.
Test replay can supply an explicit tile and chunk size. Scale strides do not
participate in the key. Each launch passes local strides to the CE kernel.

Python owns the process group, symmetric allocations, peer mappings and
collective reset and close. C++ computes the payload, scale, flag, ticket and
epoch layout. Cached plans borrow stable addresses from the workspace.

- BF16 CE shares one capacity buffer. Warm 4-byte and 16-byte output
  alignments separately. Weight exchange reuses the same buffers across M
  for each N. Resident plans share storage only for the same M, grid size, producer count and flag protocol.
- Prequantized FP8 packets share a capacity buffer and transport
  across M/N within each layout. Row and tile packets have separate readiness
  protocols, so each layout allocates once on first use. Native-layout CE
  shares its activation and scale allocations and retirement epoch across
  M/N. Each native plan keeps its own staging tickets for its CTA grid.
  FP8 peer plans use one double buffer per warmed shape so different
  grids can replay independently.
- Fixed-shape FP8 selects a single wire format. A different fixed shape
  requires a separate workspace. RS reuses its capacity-based buffer.

The JIT cache is separate. A normal call needs no configuration query.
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
    group, mode="channelwise", fixed_shape=(M, N, K))
deep_gemm.fp8_all_gather_gemm_nt(a, (qb, sb), out, workspace=workspace)

# For blockwise weights, create a separate workspace instead:
# workspace = deep_gemm.get_workspace_for_all_gather_gemm(
#     group, mode="blockwise", fixed_shape=(M, N, K))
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
    group, num_max_rows=65536, k=K, mode="blockwise")
deep_gemm.fp8_all_gather_gemm_nt(
    (qa, sa), (qb, sb), out, workspace=workspace)
# Channelwise: mode="channelwise", sa:[M / TP, 1], sb:[N, 1].
```

Pass `(qa, sa)` for prequantized activations. For K divisible by 512 up
to 8192, automatic selection starts with the BF16-input FP8 plan. Both
formats can use a packed peer producer when the shard and its total
outbound traffic fit the pipeline budget. Producer warps forward existing
codes and send aligned 32-row scale lines. Masked stores at the edges
preserve scales owned by adjacent ranks. Strided input scales are compacted
on the caller stream before a peer launch.

Copy plans can pack codes and scales into one payload. Short dots can
reuse one readiness check per owner across a long shard. Native-layout
Blockwise plans overlap weight loads with the wait for incoming panels.
When a wide projection has enough local work to hide a whole transfer,
the scheduler groups three row tiles to reuse weights. Channelwise
plans use aligned rank packets on narrow grids and compare a taller
tile against the active register and shared-memory budgets for short
tails. Explicit tiles and other K sizes retain native-layout copies.

For fused quantization use a fixed-shape workspace and pass the BF16 shard.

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
  buffers. All paths require 4-byte-aligned BF16 output pointers. An odd
  BF16 storage offset violates paired-store alignment even for contiguous views.
- All BF16-input FP8 producers require an activation address aligned to
  8 bytes for channelwise and 16 bytes for blockwise. Prequantized FP8
  activations require 16-byte alignment for vector loads, including partial
  tiles staged by native CE. A contiguous view can be misaligned. `.contiguous()`
  does not realign an already-contiguous tensor. Use a fresh aligned allocation
  or `.clone()` when realignment is needed.
- Serialize calls and Graph replays on one caller stream. Operand producers
  must precede the call on that stream. Independent concurrent streams need
  separate workspaces. Keep operands and outputs alive until their work and
  captured Graphs retire.
- Create workspaces collectively before capture. Warm every used shape and
  explicit configuration outside capture. Recreate a workspace to
  exceed its capacity. Do not create, reset or close it inside capture.
- After retiring outstanding work and releasing captured Graphs, call
  `workspace.close()` collectively. Close is idempotent. Closed workspaces
  cannot be reused. All public workspaces expose collective `reset_state()` for reuse
  with retained Graphs. Internal layouts and native handles are not public attributes.

Workspace close releases owned CE streams and queues after outstanding readers retire.

## Build and JIT

Build directly from the checkout with the native PPU SDK, SAIL PyTorch
and the pinned submodules. As in ReduceScatter, PyTorch exposes the PPU
through `torch.cuda` and `at::cuda`. The C++ transport uses HGGC streams
and passes `hggcStream_t` handles directly to PyTorch.

```bash
git submodule update --init --recursive
python3 setup.py bdist_wheel
python3 -m pip install --force-reinstall dist/*.whl
```

Run tests against the installed wheel. Correctness checks use a PyTorch
quantization reference. The FP8 performance baseline additionally requires
SGLang's quantization kernels.

## Profiling and replay

Set `PPU_LIB_SHOW_PARAMS=1` to export one `[DeepGemm] --format=AllGatherGemm,...`
record per host launch. BF16 NN records include `layout:nn`. Set `show_log=1` to inspect the selected route, tile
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
torchrun --standalone --nproc-per-node=2 tests/test_all_gather_gemm.py --check-mismatch --output results/mismatch.json
torchrun --standalone --nproc-per-node=2 tests/test_all_gather_gemm.py --check-large-copy --output results/large.json
torchrun --standalone --nproc-per-node=8 tests/test_all_gather_gemm.py --output results/checks.json
torchrun --standalone --nproc-per-node=8 tests/test_all_gather_gemm.py --precision blockwise --output results/blockwise.json
torchrun --standalone --nproc-per-node=2 tests/test_all_gather_gemm.py --benchmark --ms 256 512 1024 2048 --n 6944 --k 4096 --output results/performance.json
```

`--precision` selects bf16/channelwise/blockwise/all; correctness is the default.
The shared checks cover changing inputs/weights, rank skew, retained Graphs,
source/output canaries, reader retirement, counter wrap, invalid aliases,
compile-only output preservation, misaligned inputs and single-rank scale stride changes. BF16 also checks mixed
shapes, reset with retained Graphs, nonaligned source views and cold capture.
FP8 exercises peer, packet CE and native CE, rejects offset BF16 outputs
with guard elements, and measures peak memory while warming multiple M/N
buckets and replaying older Graphs. The bounded TP2 mismatch test requires
both ranks to reject inconsistent initialization and divergent LUT decisions
before rendezvous. The optional TP2 large-copy test checks the last FP8
vector of each row for both scale layouts with more than 2 GiB per shard.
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
