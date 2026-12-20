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
"${launch[@]}" tests/bench_mega_moe.py --case deepseek_v41_flash --ep 32 \
    --num-tokens 8 32 64 128 1024 --routing random --num-shared-experts 1 \
    --reference-tokens 8 --baseline serial --stage-timing
```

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
