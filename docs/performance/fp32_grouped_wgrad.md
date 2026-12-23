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

## Direct comparison against PR #260

The baseline is the upstream PR #260 merge commit `0869caa` with its
pinned dependencies. The candidate uses the PR #385 implementation at
`d6440b4`. Both ran on the same M890P with SDK 2.2.0-663c22 and vendor
Torch compatibility patches confined to host integration. The baseline
host build needed the SDK CUDA include directory, which was kept out of
the JIT compiler environment to avoid duplicate device headers. The order was
baseline, candidate, candidate, baseline, with the same capture and timing
protocol as the current-main comparison.

Both BF16 paths matched the saved results bit for bit. The FP32 replays
checked sampled gradients after two updates from nonzero destinations.
Both packed FP32 columns are unpadded with `c=d`. The copies are FP32
destination copies for the separate-expert-buffer case.

Direct BF16 output was 1.49× to 2.50× faster in the four captures. Packed
Qwen FC2 FP32 accumulation was 1.45× faster on rank 0 and 1.59× faster on
rank 16. The other six packed FP32 cases stayed within 1.6%. Direct
accumulation into separate FP32 expert buffers was 1.07× to 1.57× as fast as
the no-pad baseline with buffer copies.

### BF16 overwrite

| Capture | Projection | PR #260 FP32 + cast µs | PR #385 direct BF16 µs | PR #260 TFLOP/s | PR #385 TFLOP/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| EP16 capture | fc1_wgrad | 13884.48 | 8891.25 | 222.2 | 347.0 | 1.56× |
| EP16 capture | fc2_wgrad | 6824.92 | 4584.38 | 226.0 | 336.5 | 1.49× |
| Derived ETP4 | fc1_wgrad | 9800.29 | 5790.35 | 141.7 | 239.8 | 1.69× |
| Derived ETP4 | fc2_wgrad | 7911.31 | 3161.33 | 87.8 | 219.6 | 2.50× |

### FP32 accumulation

| Capture | Projection | PR #260 packed µs | PR #385 packed µs | PR #260 with copies µs | PR #385 direct per expert µs |
| --- | --- | ---: | ---: | ---: | ---: |
| R736 rank 00 | FC1 | 1625.87 | 1600.92 | 1738.06 | 1570.27 |
| R736 rank 00 | FC2 | 941.18 | 937.25 | 1011.46 | 949.64 |
| R736 rank 16 | FC1 | 1609.01 | 1609.26 | 1735.52 | 1599.92 |
| R736 rank 16 | FC2 | 858.87 | 858.25 | 932.93 | 875.23 |
| Qwen rank 00 | FC1 | 2821.77 | 2809.81 | 3668.14 | 2793.56 |
| Qwen rank 00 | FC2 | 2645.35 | 1824.40 | 3134.30 | 1995.82 |
| Qwen rank 16 | FC1 | 2647.42 | 2649.90 | 3508.66 | 2634.44 |
| Qwen rank 16 | FC2 | 2266.11 | 1421.23 | 2694.40 | 1810.12 |

## Current upstream comparison

Measured PR implementation `45df8f3` against upstream `a80f571` on one idle 39-CU M890P with SDK
2.2.0-663c22. Both builds used the same vendor Torch host compatibility
patch. The run alternated process order (main, PR, PR, main). Values are
medians of two process medians, each based on nine graph-event samples
with 16 calls per sample. TFLOP/s counts the same useful routed work for
both paths. Speedup is upstream latency divided by PR latency.

For eligible packed FP32 calls with `N=640`, the GPU checks the live row
count before either tile kernel runs. The wide path handles the last 128
columns without padding the inputs. Short routes keep the narrow tile.
The timing includes both launches, including the one that returns early.

### GEMM only, packed FP32 accumulation

Both paths accumulate into the same layout with `c=d`. The inputs are ready before timing.

| Capture | Projection | Upstream path | PR path | Upstream µs | PR µs | Upstream TFLOP/s | PR TFLOP/s | Speedup |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| R736 rank 00 | FC1 | No-pad | No-pad | 1617.08 | 1606.41 | 329.5 | 331.7 | 1.01× |
| R736 rank 00 | FC2 | No-pad | No-pad | 928.96 | 937.36 | 286.8 | 284.2 | 0.99× |
| R736 rank 16 | FC1 | No-pad | No-pad | 1612.32 | 1612.56 | 335.6 | 335.5 | 1.00× |
| R736 rank 16 | FC2 | No-pad | No-pad | 858.88 | 858.71 | 315.0 | 315.0 | 1.00× |
| Qwen rank 00 | FC1 | No-pad | No-pad | 2811.53 | 2792.57 | 283.3 | 285.2 | 1.01× |
| Qwen rank 00 | FC2 | No-pad | No-pad | 2649.06 | 1623.53 | 150.3 | 245.3 | 1.63× |
| Qwen rank 16 | FC1 | No-pad | No-pad | 2648.37 | 2648.03 | 229.3 | 229.3 | 1.00× |
| Qwen rank 16 | FC2 | No-pad | No-pad | 2258.84 | 1393.15 | 134.4 | 217.9 | 1.62× |

### GEMM only, Qwen FC2 versus upstream padded contiguous

Upstream receives host-visible padded expert lengths and starts with both operands already padded.

| Capture | Projection | Upstream path | PR path | Upstream µs | PR µs | Upstream TFLOP/s | PR TFLOP/s | Speedup |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen rank 00 | FC2 | Padded GEMM | No-pad | 1662.22 | 1623.53 | 239.6 | 245.3 | 1.02× |
| Qwen rank 16 | FC2 | Padded GEMM | No-pad | 1390.60 | 1393.15 | 218.3 | 217.9 | 1.00× |

### BF16 output, including upstream output conversion

Upstream casts a preallocated FP32 result to BF16. All four captures matched bit for bit.

| Capture | Projection | Upstream path | PR path | Upstream µs | PR µs | Upstream TFLOP/s | PR TFLOP/s | Speedup |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| EP16 capture | FC1 | No-pad FP32 + cast | Direct BF16 | 13891.92 | 8903.85 | 222.1 | 346.5 | 1.56× |
| EP16 capture | FC2 | No-pad FP32 + cast | Direct BF16 | 6825.37 | 4583.29 | 226.0 | 336.6 | 1.49× |
| Derived ETP4 | FC1 | No-pad FP32 + cast | Direct BF16 | 9795.10 | 5805.02 | 141.8 | 239.2 | 1.69× |
| Derived ETP4 | FC2 | No-pad FP32 + cast | Direct BF16 | 7942.90 | 3150.68 | 87.4 | 220.4 | 2.52× |

### Separate FP32 destinations, including upstream buffer copies

Upstream copies gradients into and out of the packed destination. FP32 correctness was checked after two updates from nonzero gradients.

| Capture | Projection | Upstream path | PR path | Upstream µs | PR µs | Upstream TFLOP/s | PR TFLOP/s | Speedup |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| R736 rank 00 | FC1 | No-pad + destination copies | Direct per expert | 1744.92 | 1566.03 | 305.4 | 340.2 | 1.11× |
| R736 rank 00 | FC2 | No-pad + destination copies | Direct per expert | 1009.04 | 955.94 | 264.0 | 278.7 | 1.06× |
| R736 rank 16 | FC1 | No-pad + destination copies | Direct per expert | 1731.89 | 1600.69 | 312.4 | 338.0 | 1.08× |
| R736 rank 16 | FC2 | No-pad + destination copies | Direct per expert | 933.98 | 875.93 | 289.6 | 308.8 | 1.07× |
| Qwen rank 00 | FC1 | No-pad + destination copies | Direct per expert | 3678.78 | 2787.54 | 216.5 | 285.7 | 1.32× |
| Qwen rank 00 | FC2 | No-pad + destination copies | Direct per expert | 3137.35 | 1998.43 | 126.9 | 199.3 | 1.57× |
| Qwen rank 16 | FC1 | No-pad + destination copies | Direct per expert | 3509.33 | 2637.11 | 173.0 | 230.3 | 1.33× |
| Qwen rank 16 | FC2 | No-pad + destination copies | Direct per expert | 2682.63 | 1793.57 | 113.2 | 169.3 | 1.50× |

### Training inputs, including upstream input packing

Both paths start with unpadded operands. Upstream copies valid rows into preallocated zero-padded buffers before GEMM. Allocation, routing metadata, and initial zeroing are outside the timer.

| Capture | Projection | Upstream path | PR path | Upstream µs | PR µs | Upstream TFLOP/s | PR TFLOP/s | Speedup |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen rank 00 | FC2 | Input packing + padded GEMM | No-pad | 2807.45 | 1623.53 | 141.8 | 245.3 | 1.73× |
| Qwen rank 16 | FC2 | Input packing + padded GEMM | No-pad | 2250.92 | 1393.15 | 134.9 | 217.9 | 1.62× |

The `N=640` screen also tested balanced, partially empty, and skewed
routes, including large operand capacity with few live rows. Choosing the
wide tile from capacity alone slowed sparse routes. Running both tile
widths inside one CTA with separate barriers also slowed sparse routes.
The device-side guard selects which kernel does the work without changing
the Python API or synchronizing with the host.

All 14 no-pad check-in cases passed. The routing case replays one graph with
short and long route counts over the same operands and checks the entire
FP32 output and surrounding guards. On a separate idle M890P, the dispatch
was 1.05× to 1.82× as fast as upstream no-pad across 20 synthetic cases. The
largest relative slowdown versus the previous PR revision was the shortest
one-expert synthetic case, from 32.27 µs to 34.52 µs. Upstream took
40.04 µs on that case.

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

For eligible packed FP32 calls with `N=640`, the M890 path also selects
a 256×256×64 tile with three stages when the actual row total is at
least 2,048 per expert on average. The device reads the last expert end
and enables one of the two kernel launches. The final output tile
stores only its valid column stripes. Other widths use the prior policy.

### Production dispatch replay

All 16 GPU checks passed through the existing `KGroupedNopad` check-in runner.

```bash
python tests/run_deep_gemm.py --require_supported \
  --format 'KGroupedNopad,data_type:bf16,groups:6,m:256,n:256,k:338,distribution:[0,1,65,0,257,15],a_capacity:383,b_capacity:447,bf16_output:1'
```

The tables compare native FP32 `c=d` before and after the guarded dispatch
using the median of two passes per build.

| Capture | Projection | Previous FP32 µs | Updated FP32 µs | Speedup |
| --- | --- | ---: | ---: | ---: |
| r736-rank00 | FC1 | 1618.7 | 1631.2 | 0.99× |
| r736-rank00 | FC2 | 925.6 | 933.3 | 0.99× |
| r736-rank16 | FC1 | 1607.2 | 1606.0 | 1.00× |
| r736-rank16 | FC2 | 859.8 | 858.1 | 1.00× |
| Qwen-rank-00 | FC1 | 2807.5 | 2809.5 | 1.00× |
| Qwen-rank-00 | FC2 | 2657.7 | 1830.0 | 1.45× |
| Qwen-rank-16 | FC1 | 2647.6 | 2648.3 | 1.00× |
| Qwen-rank-16 | FC2 | 2298.7 | 1417.3 | 1.62× |

| M | N | Experts | Routing | Previous FP32 µs | Updated FP32 µs | Speedup |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 2048 | 640 | 16 | balanced | 497.7 | 371.0 | 1.34× |
| 2048 | 640 | 16 | skew | 1034.8 | 699.5 | 1.48× |
| 2560 | 640 | 32 | balanced | 1206.3 | 1033.4 | 1.17× |
| 2560 | 640 | 32 | skew | 2363.5 | 1497.3 | 1.58× |
| 3072 | 896 | 32 | balanced | 2014.1 | 1619.2 | 1.24× |
| 3072 | 896 | 32 | skew | 4666.5 | 2542.9 | 1.84× |
| 4096 | 1152 | 16 | balanced | 1595.3 | 1345.7 | 1.19× |
| 4096 | 1152 | 16 | skew | 2568.4 | 1670.0 | 1.54× |
| 4608 | 1408 | 32 | balanced | 4408.8 | 4374.8 | 1.01× |
| 4608 | 1408 | 32 | skew | 7439.4 | 7470.8 | 1.00× |
| 2560 | 640 | 32 | moderate | 748.7 | 744.1 | 1.01× |
| 2048 | 512 | 8 | r736-like | 872.8 | 871.3 | 1.00× |
| 2560 | 512 | 32 | aligned | 972.6 | 969.8 | 1.00× |

### BF16 overwrite runner

The standard runner captures the BF16 overwrite path when the case specifies
both `bf16_output:1` and `graph_replay:1`. The check-in case updates the input
and device expert offsets between replays and checks that empty experts
write zeros.

```bash
python tests/run_deep_gemm.py --require_supported \
  --format 'KGroupedNopad,data_type:bf16,groups:3,m:64,n:64,k:130,bf16_output:1,graph_replay:1'
```

For timing, pass a fixed workload to `--benchmark`. The runner warms up the
direct BF16 call and reports GPU-event latency over 60 CUDA Graph replays.
Throughput counts `2 × M × N × logical routed rows`. Empty workloads print a
timing skip. The correctness-only `graph_replay:1` mode exercises multiple
routes, while `--benchmark` uses the specified fixed route.

```bash
python tests/run_deep_gemm.py --require_supported --benchmark \
  --format 'KGroupedNopad,data_type:bf16,groups:6,m:256,n:256,k:338,distribution:[0,1,65,0,257,15],a_capacity:383,b_capacity:447,bf16_output:1'
```

### Upstream merge

The merge with upstream main at `a80f571` adopts its architecture-specific
include paths. The compact wgrad host launcher and tile policy now live under
`ppu0015` beside the existing no-pad wgrad implementation. The performance
tables above retain their original comparison baseline at `5d6bf81`.

The review of #260 calls for consistent no-pad naming and a representative
workload in the shared check-in format. The launcher, policy, and device kernel
use no-pad wgrad names. The existing unequal-capacity BF16 case triggers the
API checks. The packed regression applies both sides of the 32,768-row
capacity threshold to the same operand addresses and expert ends, with NaNs in
the unused rows.

The no-pad BF16 modes share the existing `Bf16KGroupedNopadRuntime`,
`KGroupedNopadGemmArgs`, launch, and profiling code. Tile selection and the
device epilogues handle the output mode. The device pipeline uses CuTe's
compile-time boolean tags so both the HGCC and HGRTC paths can parse it.

The merged runtime passed all 16 contract checks, BF16 and FP32 graph
replay, and the BF16 timing smoke test on M890P with SDK 2.2.0-663c22.
The local build used vendor Torch compatibility changes outside the PR.

A packed FP32 boundary replay used G=16, M=2048, N=640 and the same operand
addresses, expert ends, and initialized gradients within each pair. Each
kernel produced bitwise-equal results across the capacity boundary.

| Routed rows | Capacity 32,767 | Capacity 32,768 |
| ---: | ---: | ---: |
| 133 | 19.48 µs | 20.05 µs |
| 32,752 | 502.20 µs | 370.44 µs |

Values are medians of seven CUDA Graph timing rounds, with twenty replays
per round and alternating capacity order.

HGRTC compile-and-run also passed for BF16 overwrite and FP32 accumulation at
K=17, M=N=128, with precompiled headers enabled and disabled.

### Follow-up for the PR #260 review

All no-pad output modes now use one host dispatcher and one argument setup.
The standard check-in cases cover BF16 output guards and graph replay.
Focused checks cover the pointer table, invalid API arguments, and the packed
capacity boundary. All 14 no-pad check-in cases passed on M890P.

Compared with `abacbd9`, all eight matched JIT configurations had identical
native instructions and register and stack usage. In an ABBA run over eight
captures, BF16 overwrite latency moved by −0.42% to +1.07%, packed FP32 by
−0.07% to +1.27%, and indirect FP32 by −0.50% to +0.21%. A reverse-order
repeat on the two Qwen FC2 captures put all six comparisons within 0.48%.
The measurements used complete-output CUDA Graph replays.
