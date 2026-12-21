# W4A4 MegaMoE with local FP8 shared experts

On M890P, the routed branch uses MXFP4 and the local branch uses FP8 E4M3.
Every valid local input receives the shared contribution once, including tokens
with no valid route. Padding contributes zero. Router weights only multiply the
routed outputs.

## Prepare weights and workspace

Let H be the hidden dimension, I the routed intermediate dimension and S the
number of local shared experts. Concatenate their gate rows followed by their up
rows for W1 and concatenate their input channels for W2. Quantize the combined
matrices per output channel. W1 has shape [2 S I, H], W2 has shape [H, S I],
and their contiguous FP32 scales have shapes [2 S I, 1] and [H, 1]. The FP8
scale convention is dequantized value = stored FP8 value × scale. Prepare weights
once before capture. Keep all buffers and weight tensors alive through replay.

```python
import deep_gemm as dg

buf = dg.SymmBuffer(group, experts, capacity, topk, hidden, intermediate,
                    num_shared_experts=1)
shared_up, shared_down = dg.transform_weights_for_mega_moe(
    (w1_fp8, w1_scale), (w2_fp8, w2_scale))

# routed_up and routed_down are the separately prepared MXFP4 weights.
def forward(x, ids, weights, y):
    dg.mega_moe_pre_dispatch(
        x, ids, weights, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
        num_tokens=x.shape[0], shared_x_sf=buf.shared_l1_acts_sf)
    dg.fp4_fp4_mega_moe(
        y, routed_up, routed_down, buf,
        shared_l1_weights=shared_up, shared_l2_weights=shared_down)
    return y
```

Capture both calls together. Pre-dispatch prepares both input formats, records
valid rows and resets local state. Shared GEMM1 overlaps the routed input copy.
Its gated activation uses FP32 accumulators, rounds the activation to BF16 and
then quantizes each row across the full shared width using one FP32 scale.
Shared GEMM2 produces local BF16 output. The final reduce includes this value
before accumulating weighted routed outputs. The serial baseline rounds the
first projection to BF16 before activation and adds two BF16 results, so use a
numerical comparison for Shared.

## Validation and profiling

Use the same environment on each rank. For EP32, run the following commands on
four nodes with NODE_RANK set to 0 through 3 and MASTER_ADDR pointing at node 0.
The serial reference requires sgl_kernel. DG_MEGAMOE_FP4_DECODE=1 opts into a
single compute kernel for eligible short batches. Pre-dispatch is timed in both
paths. Split synchronization uses the staged path.

```bash
export DG_MEGAMOE_FP4_DECODE=1
launch=(torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port=31861)
"${launch[@]}" tests/test_megamoe_shared_fp8.py --case deepseek_v41_flash --tokens 32 --shared 1
for model in deepseek_v41_flash kimi_k3 mini_m3 qwen4_max; do
    "${launch[@]}" tests/bench_mega_moe.py --case "$model" --ep 32 \
        --num-tokens 1 2 3 4 8 16 32 64 91 128 256 512 1024 \
        --routing random --num-shared-experts 1 --reference-tokens 8 \
        --baseline serial --stage-timing
done
```

For this eager benchmark compare `routed_only_stage_timing`,
`baseline.stage_timing` and `stage_timing` within each JSON result. Average
`full_us_by_rank` for the trace metric. The separate event timer reports a
median of rank maxima. It includes host submission gaps in eager mode.
Use `--reference-tokens 0` to check all rows. To exercise staged execution
on the same shapes, set `DG_MEGAMOE_FP4_DECODE=0` on all ranks.

For eligible decode shapes, local FP8 GEMM1 uses the non-copy CTAs. Only
CTAs with a valid FP8 tile increment the ready count. A subset quantizes whole
rows and publishes a second count. CTAs leaving the routed GEMM1 queue can
then run shared GEMM2 before fetching their routed GEMM2 work. The existing
scatter barrier joins all output writers. Both projections use the routed CTA size.

## Choosing a local FP8 tile

The host runs `select_shared_fp8_tile` independently for each projection.
It uses the local input shape and the selected routed launch. It has no
routing histogram, model identifier or per-candidate driver query. The FP8
mainloop has a four-stage ring. The FP4 and FP8 phases reuse storage, so
the allocation is the larger of the two requirements. The FP4 register
estimate and the channelwise FP8 estimate also describe separate lifetimes.

Rank candidates first by predicted resident CTAs, then by the SMEM limit
even when registers appear to limit occupancy. This protects kernels where
the compiler uses fewer registers than predicted. The CTA size includes
scatter warps on the pipelined down projection. If a four-warp N split
cannot keep the SMEM budget, try a smaller N split with the same threads.

For a candidate with G available CTAs and P tiles, the traffic score is
(P + ceil(P / G) × G) × (BM + BN). The second term charges for a partial
last wave. Exclude copy CTAs from G on the up projection. Prefer a larger
aligned K step on a tie. This score ranks tiles within a projection. The
driver checks the compiled kernel's occupancy at launch.

Each compute CTA takes one W1 tile before any CTA takes a second tile.
In staged execution, quantization can overlap routed W1 when the local
rows fit one M tile, the W1 tiles fit one compute wave, and at most half
of the writers are needed for quantization. For a projection of width N,
there are ceil(N / BN) writers and ceil(rows / warps per CTA) workers
in this case. Only workers wait for the active writers. Larger projections
retain the end-of-stage barrier so an early wait cannot occupy most CTAs.
Single-kernel decode uses the readiness counters for both projections.

The benchmark reports fused, serial and routed-only GPU traces. Compare like
metrics within the same run. The serial branch adds input quantization, FP8
GEMM1, gated activation with FP8 quantization, FP8 GEMM2 and BF16 addition.
The first three belong to Stage1, the remaining two to Stage2. A single compute
kernel has only a full duration. The random benchmark uses the repository's
synthetic routes and differs from OperatorsForge Zipf replay.

## EP32 measurement scope

The deployment study at a99e184 compared the same BF16 inputs, routed
assignments and synthetic local FP8 weights in three paths. The local expert
width equalled the routed intermediate width. The profiler recorded one graph
replay per path after warmup. Full latency is the sum of GPU kernel durations
averaged over 32 ranks. A reduction is 1 − sum(fused) / sum(serial).

| Model | Decode serial / fused (µs) | Decode reduction | T1024 serial / fused (µs) | T1024 reduction | Faster cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | 362.29 / 340.25 | 6.08% | 2473.34 / 2414.90 | 2.36% | 65/65 |
| Kimi K3 | 517.89 / 500.77 | 3.31% | 2835.43 / 2839.25 | −0.14% | 59/65 |
| MiniMax M3 | 292.46 / 274.27 | 6.22% | 1785.30 / 1728.42 | 3.19% | 65/65 |
| Qwen4 Max | 544.06 / 521.31 | 4.18% | 4656.14 / 4613.59 | 0.91% | 56/65 |

Each model used five Zipf inputs at each of 1, 2, 3, 4, 8, 16, 32, 64, 91,
128, 256, 512 and 1024 tokens per rank. The first 12 sizes form the decode
aggregate. One sample per input leaves small deltas sensitive to noise.
Flash T1 and T2 had baseline spikes. Excluding both sizes gives 4.42% for
the remaining 50 Flash decode cases. Qwen T1024 improved for two of five
inputs, with a median reduction of −0.54%. These measurements isolate the
benefit of fusing the local expert. They use replay routing and synthetic
weights and do not estimate end-to-end model latency.

### Resource-aware FP8 replay at 30d0c12

This run used four M890P nodes, eight ranks per node at 1300 MHz, and the
13 sizes listed above. The OperatorsForge EP32 worker replayed the five Zipf
distributions per size from the model's TP1 BF16 case list with one synthetic
shared expert (weight seed 20261022). Each path reused the same input and
routing. The random CLI above checks the three paths with different routes.
The results below include pre-dispatch and use one profiled graph replay.

| Model | Routed µs | Serial µs | Fused µs | Reduction vs serial | Overhead vs routed | Faster than serial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | 470.03 | 518.79 | 496.36 | 4.32% | 5.60% | 65/65 |
| Kimi K3 | 637.19 | 693.59 | 676.74 | 2.43% | 6.21% | 62/65 |
| MiniMax M3 | 329.11 | 404.76 | 381.44 | 5.76% | 15.90% | 63/65 |
| Qwen4 Max | 788.87 | 857.58 | 821.30 | 4.23% | 4.11% | 56/65 |
| All | 556.30 | 618.68 | 593.96 | 4.00% | 6.77% | 246/260 |

The 240 decode cases saved 4.71% against serial. The 20 prefill cases
covered only T1024 and saved 2.77%. Routed-only took longer than serial
for Flash T1 at Zipf 0.8 and Qwen T512 at Zipf 2.6. Keeping those samples
gives the table above. Excluding both gives a 4.02% reduction and 7.19%
overhead. All 260 launches preserved the routed grid and passed the
0.003 tolerance across 32 ranks (maximum calc_diff 0.001120).
Equal grid sizes alone cannot establish equal tensor core utilization.

At T1024 Kimi saved 57.57 µs in Stage1 and spent 48.03 µs more in Stage2
than serial. The FP8 down projection has 56 tiles for 39 CTAs. Flash has
80 for 39. The latter leaves just two tiles in the last wave. Those counts
describe the FP8 work only. CTAs can also execute routed work.

### Follow-up on routed work inside both paths

A separate routed-only comparison against 30d0c12 screened 160 cases.
For wide, aligned single-kernel up projections, aaaa0a8 uses a contiguous
N layout to quantize the 64×64 warp output directly in registers.
The affected 20 Kimi cases at T32, T64, T91 and T128 saved 1.55% in aggregate.
For whole-panel FP4 copies, c4198cd budgets 24 int4 loads per lane. Rows
of five or six 512-byte chunks use four rows per window, matching the
32-load experiment. Eight-chunk rows retain the original two-row window.
The experiment saved 1.44% over 20 Flash cases at T128 through T1024 and
0.86% over 30 MiniMax cases at T64 through T1024.

The c4198cd three-path replay covered those 70 affected cases. Mean
routed, serial and fused times were 718.29, 810.07 and 783.12 µs.
Fusion saved 3.33% against serial and cost 9.03% over routed. It won
67 of 70 comparisons with unchanged grids and maximum calc_diff 0.000244.
This subset has a different workload mix from the 260-case run. The two
replays do not replace the full four-model routed-only comparison.

### Scheduling short shared up projections

After a compute CTA publishes its own routes, it can execute local W1
while CTA 0 builds the expert layout. Assign W1 tiles and their quantizers
from the highest CTA index down so the low indices can start reshaping
routed input scales. Copy CTAs stay out of the local projection. This
uses the existing early quantization condition and requires split sync
to be off. The other W1 schedules and W2 keep their previous ordering.

A paired EP32 replay compared this schedule with the fused kernel at
72c23d6. Each model used five Zipf inputs per size at 1, 4, 16, 32, 64,
91, 128, 256 and 1024 tokens per rank. The first seven sizes qualified
in this sample. The table reports full GPU kernel time for those inputs.

| Model | Previous µs | Earlier W1 µs | Reduction | Faster cases |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | 235.39 | 230.80 | 1.95% | 27/35 |
| Kimi K3 | 397.88 | 386.73 | 2.80% | 34/35 |
| MiniMax M3 | 198.74 | 187.70 | 5.55% | 35/35 |
| Qwen4 Max | 339.22 | 330.39 | 2.60% | 27/35 |
| All eligible | 292.81 | 283.91 | 3.04% | 123/140 |

The 100 eligible single-kernel cases saved 4.66% in aggregate. For the
40 eligible staged cases, Stage1 including pre-dispatch took 173.27 µs
before and 168.21 µs after. Stage2 rose from 222.46 to 225.66 µs, leaving
a 0.47% full reduction. The other 40 inputs used the same schedule in
both paths and measured 0.69% slower in the second path. Including those
inputs gives a 0.64% reduction across all 180 cases. All paired fused
outputs matched elementwise on 32 ranks. One timed replay per input
limits conclusions about small differences.

An independent three-path replay of the final patch used all 13 sizes listed
above. Routed, serial and fused averages were 554.00, 617.85 and 586.31 µs.
Fusion saved 5.10% against serial and added 5.83% over routed. It won all
240 decode cases (6.59% aggregate reduction) and 16 of 20 T1024 cases
(2.57% reduction). The largest regression against serial was 0.95% on
Kimi T1024. The fused grid matched the routed grid throughout. Maximum
calc_diff was 0.001120 across the 260 cases and 32 ranks.
