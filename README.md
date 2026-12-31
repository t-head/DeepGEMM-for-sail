# DeepGEMM

## Overview

This repository is a PPU-oriented fork of [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), a unified high-performance tensor cell kernel library for modern large language model workloads. It brings together low-precision GEMMs (FP8, FP4, BF16), fused MoE (with implicit permute) kernels, MQA scoring for the lightning indexer, HyperConnection (HC), and related primitives into a single cohesive codebase adapted for T-Head PPU hardware.

DeepGEMM for PPU focuses on the supported core computation primitives used by dense models, MoE models, and related LLM workloads. The fork updates the build and runtime path for the PPU SDK environment, replaces the original device-specific assumptions with PPU-oriented execution requirements, and extends the supported layouts and data types for PPU use cases.

Supported PPU platforms include Zhenwu 610 / 610E / 810 / 810E / M890. Runtime compilation is handled through the PPU toolchain, with HGCC / HGRTC support exposed through the JIT configuration options.

## Core Features and Optimizations

The PPU-oriented fork provides the following core capabilities and optimizations:

- **PPU runtime and JIT integration**: The runtime compilation path is adapted to the PPU SDK environment. Kernel compilation, compiler selection, debug output, and cache behavior are controlled through PPU-oriented JIT environment variables such as `DG_JIT_USE_HGRTC`.
- **Supported precision modes**: The PPU version supports INT8, FP4, FP8, and BF16 across non-grouped GEMM and grouped GEMM layouts, covering both dense GEMM and MoE grouped GEMM scenarios.
- **Standalone activation on 810E and M890** supports SiLU, SiTU, STEP and OAI SwiGLU with BF16 and per-token INT8 output for dense and masked expert batches. M890 also supports per-row/per-block FP8, MXFP4 and MXFP8.
- **W4A8 MoE on M890**: E4M3 per-row activations and group-32 MXFP4 weights, with FP32 accumulation and BF16 output for nopad, masked, and fused routing layouts.
- **NVFP4 W4A8 on M890**: E4M3 activations and group-16 NVFP4 weights for dense, nopad, masked, and fused routing GEMMs, with fused decoding or per-call decode-to-FP8 execution.
- **A8W4 INT8 MoE**: INT8 per-token activations and portable packed signed-INT4 per-channel weights, with INT32 accumulation and BF16 output for nopad and masked grouped layouts on Zhenwu 610 / 610E / 810 / 810E (PPU001).
- **Additional nopad grouped GEMM layout**: In addition to contiguous and masked grouped GEMM layouts, this fork introduces a nopad layout. It uses an index tensor to describe per-expert token counts, avoiding mandatory M-block padding for variable-token MoE workloads and reducing unnecessary data movement.
- **AIU-oriented alignment requirements**: The PPU version replaces the original alignment assumptions with AIU-aligned scaling factors and AIU-aligned utility tensors, matching the data movement requirements described by this fork.
- **Warp interleave execution design**: The PPU kernels adopt a warp interleave design to overlap data movement, MMA instructions, and promotion operations during GEMM execution.
- **PPU-oriented scheduling and block-size choices**: The fork keeps the unified scheduler, rasterization strategy, fully JIT design, and unaligned block-size support, while enabling PPU-oriented larger block sizes up to `256x256`.

## Release Notes

[Latest Release](https://github.com/t-head/DeepGEMM-for-sail/releases/latest) · [Changelog](CHANGELOG.md)

### 1.1.0+v1.2.0

- **New on M890** — fused BF16/FP8 GEMM + ReduceScatter, experimental DeepSeek
  V4.1 Flash projections, and MXFP4 output in Mega-mHC.
- **Integration changes** — MXFP4 AVG MQA returns BF16 and callers must omit
  `logits_dtype`. W4A16 grouped GEMM requires 8-byte-aligned BF16 output
  addresses. Check the release notes for pinned W4A16 VALU tile migration.

See the [1.2.0 changelog](CHANGELOG.md#110v120) for the full list of changes.

### Package versioning

- Release builds use `<base>+<release>.ppu<sdk>`. The base and release
  components come from `DEEPGEMM_VERSION` and `RELEASE_VERSION` in
  [setup.py](setup.py). The SDK component reflects the PPU SDK used to build
  the package.
- The base version is `1.1.0` and the release version is `v1.2.0`.
  The corresponding Git tag is `1.1.0+v1.2.0`. The middle number in
  `RELEASE_VERSION` increments when API changes or additions are formally
  integrated into downstream frameworks.
- Development builds use `<base>.dev<N>+<release>.ppu<sdk>.g<sha>`, where
  `N` is the commit distance reported by setuptools-scm and `sha` is the
  short commit hash.

## Quick Start

### Requirements

- Zhenwu 610 / 610E / 810 / 810E / M890
- Python 3.8 or above
- PPU SDK 2.2 or above
- PyTorch 2.1 or above
- ACTLIZE for PPU: v1.0.0

Keep the PPU SDK's `hgobjdump` executable on `PATH`. Module loading uses it to
inspect kernel symbols, including disk-cache loads; ISA export uses it as well.

### Development

Before contributing, read the [DeepGEMM development guidelines](docs/development.md).

```bash
# Submodule must be cloned recursively
git clone --recursive git@github.com:t-head/DeepGEMM-for-sail.git
python -m pip install setuptools setuptools-scm
# Make symbolic links for third-party (ACTLIZE) include directories and build
bash develop.sh

# Test all GEMM implements (normal, contiguous-grouped and masked-grouped)
python tests/test_core.py
```

### Installation

```bash
python -m pip install setuptools setuptools-scm
bash install.sh
```

Then, import `deep_gemm` in your Python project, and enjoy!

## Interfaces

The [AllGather guide](docs/ALL_GATHER_GEMM.md) covers BF16 and FP8 QKV projections,
BF16 NN input gradients, workspace lifetimes, Graph capture, dispatch and benchmarks.

#### Notices

This library focuses on high-performance tensor cell kernels and related LLM computation primitives. The default GEMM layout is NT (non-transposed LHS and transposed RHS). Dense BF16 on M890 also supports NN, TN and TT. Quantized GEMMs expect contiguous inputs with scaling factors in the layout required by the corresponding quantization recipe (for example, the blockwise FP8 recipe expects a transposed LHS scaling factor). If the layout does not match, the interfaces will fix it up internally with a set of slow PyTorch operations. For transposition or other quantization casting operations, please implement or fuse them into prior kernels independently. While the library provides some simple PyTorch utility functions, these may result in slower performance, but our primary focus is on optimizing the core kernels themselves.

#### Data Precisions

| Algorithm | INT8 | FP4 | FP8 | BF16 | W4A16 | MXFP4 W4A8 (M890) | NVFP4 W4A8 (M890) | A8W4 INT8 (PPU001) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Non-grouped** | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ |
| **Contiguous** | ✅ | ❌ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| **No-pad** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Masked** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Fused** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |

#### Normal dense GEMMs (non-grouped)

To perform a basic non-grouped FP8 GEMM, call the `deep_gemm.gemm_fp8_fp8_bf16_nt` function. For more details, please refer to the function documentation.

Dense BF16 GEMMs write the caller's contiguous BF16 or FP32 output `d[M,N]`
in place and return `None`. The table shows the logical BF16 input shapes.

| Function | A | B | Product | Device |
|---|---|---|---|---|
| `bf16_gemm_nt` | `[M,K]` | `[N,K]` | `a @ b.T` | 810E, M890 |
| `bf16_gemm_nn` | `[M,K]` | `[K,N]` | `a @ b` | M890 |
| `bf16_gemm_tn` | `[K,M]` | `[K,N]` | `a.T @ b` | M890 |
| `bf16_gemm_tt` | `[K,M]` | `[N,K]` | `a.T @ b.T` | M890 |

As in [upstream DeepGEMM at 891d57b](https://github.com/deepseek-ai/DeepGEMM/blob/891d57b4db1071624b5c8fa0d1e51cb317fa709f/csrc/apis/gemm.hpp#L367-L425),
NN, TN and TT pass transpose views to NT. For example, `bf16_gemm_tn(x, dy, d)`
and `bf16_gemm_nt(x.T, dy.T, d)` compute the same weight gradient.
On M890 each input may be contiguous or a transpose of a contiguous matrix.
NT uses the strides to select the physical layout. The kernel reads it directly,
including partial tiles. PPU AIU requires packed rows, so padded or broadcast
input matrices are unsupported.

The PPU extension accepts `compiled_dims` for compatibility (`"nk"` for NT/NN,
`"mn"` for TN/TT). It does not specialize on this argument. An optional
`configs` tuple follows it.

810E supports only `bf16_gemm_nt` with contiguous inputs. NN, TN and TT
raise a host error even when their inputs are transpose views.
GEMV/Direct paths cover narrow and partial outputs. Tiled paths require
`K>=64`, `K%32=0` and aligned inputs.
N=1 GEMV requires `K%8=0` and 16-byte-aligned inputs.

All four functions accept an optional `c`. For example, `deep_gemm.bf16_gemm_tn(a, b, d, c=d)`
accumulates `a.T @ b` into D. Omit C to overwrite D.
A full-matrix C must match D's shape, dtype and device. C and D must be disjoint or exactly
aliased with identical strides. The product and C are added in FP32 before output
conversion. All tensors must be on the current accelerator. D must not overlap
A or B. Lazy negative views of A, B and C are resolved before use. D cannot
be a lazy negative view. Empty outputs are no-ops. K=0 writes C or zero.
Compile-only mode preserves C and D, including their PyTorch version counters.

On Zhenwu M890P, all four layouts also accept a contiguous `[1, N]` row
through `c=bias` with the packed inputs described above, including when M is 1. The bias
must match D's dtype and device and use disjoint storage. Each output row
receives the bias in FP32 before conversion. See the [upstream row bias API](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md#normal-dense-gemms-non-grouped)
and [dense GEMM API contracts](docs/api/dense_fused.md).

Use `configs=(num_sms, BM, BN, BK, WM, WN, stages, (0, 0, 0))` to force a tile.
On M890 the physical NN, TN and TT layouts use a heuristic and skip the NT tuning table.
For these three layouts, explicit BM and BN must be at most 512 and divisible
by WM and WN respectively. Both warp dimensions must be positive multiples
of 16. BK and the contiguous tile widths (BM for TN/TT and BN for NN/TN)
must be 32 or a multiple of 64, up to 512. Use 2–8 stages and stay within
the configured CU count, thread and shared memory limits.

On 810E, the following additional restrictions apply.
Explicit/LUT tiles require a 16-byte-aligned product output and N divisible by
8 (BF16) or 4 (FP32); with C, this applies to the internal FP32 product.
Unsupported inputs/configurations raise host errors; see [810E checkin cases](tests/checkin/checkin_810e.list).

BF16 x FP32 dense GEMM: `deep_gemm.gemm_bf16xfp32(x, w_high, w_low,
scale, use_fp32_output=False)` computes `x @ (w_high + scale * w_low).T`
from contiguous BF16 tensors in NT layout, with FP32 accumulation.
M, N and K must be positive, and N must be even.
The wrapper accepts only these five arguments and returns BF16 by default
or FP32 when requested. No external workspace is accepted. The native
`deep_gemm.bf16xfp32_gemm_nt` additionally accepts optional `configs`.

On Zhenwu M890P, `fp8_gemm_nt` accepts a `[1, N]` row bias for E4M3FN inputs
with FP32 blockwise or channelwise scales. See the [scale shapes](docs/api/dense_fused.md#dense-fp8-gemm-with-row-bias).

#### Experimental dense projections

The following `deep_gemm.experimental` operators are supported on Zhenwu M890P.

- `bf16_gemm_nt_with_add_norm` adds a BF16 projection (`N = 1024`, `K = 2816`) to the residual in place, then applies RMSNorm to the rounded BF16 residual with epsilon `1e-6`.
- `bf16_gemm_nt_with_bias_add_norm` uses `N = K = 1024` and adds a BF16 bias of length 1024 before rounding the updated residual and applying RMSNorm.
- `bf16_gemm_nt_with_swiglu` takes BF16 weights of shape `[5632, 1024]`, with gate rows first, and writes `SiLU(gate) * up` to a BF16 output of shape `[M, 2816]`.
- `fp8_gemm_nt_segmented_k` (also available as `fp8_gemm_nt_segmented_k256`) projects E4M3FN `A[M, S, 256]` and `B[N, S * 256]` into BF16 `D[M, N]`. For any positive segment count S, the strides of A are `(S * 384, 384, 1)`.

M890P accepts FP32 block-wise or channel-wise scales. See the [scale shapes](docs/api/dense_fused.md#segmented-fp8-gemm).

#### BF16 and FP8 GEMM + ReduceScatter

`deep_gemm.fp8_gemm_nt_reduce_scatter(lhs, rhs, out, workspace=workspace)` fuses FP8 GEMM and ReduceScatter on M890 with single-host TP1/TP2/TP4/TP8. It infers M/N/K from the inputs and writes the BF16 `[M/TP,N]` shard into the caller's output tensor. FP32 scale shapes select blockwise (A1×128/W128×128) or per-row/per-channel quantization; both share the workspace returned by `deep_gemm.get_workspace_for_gemm_reduce_scatter`.

`deep_gemm.bf16_gemm_nt_reduce_scatter(a, b, out, workspace=workspace)` accepts contiguous BF16 `a[M,Klocal]` and `b[N,Klocal]` with the same output and workspace contract. It follows native dense BF16 accumulation, rounds each source partial to BF16, reduces source partials in FP32, then rounds the output to BF16. Klocal must be a positive multiple of 32. The BF16 fused path is validated on M890 with offline JIT compilation.

For column-parallel input gradients on M890, `deep_gemm.bf16_gemm_nn_reduce_scatter(dy, w, dx, workspace=workspace)` computes `ReduceScatter(dy @ w)`. It reads packed BF16 `dy[M,Klocal]` and `w[Klocal,N]` directly and writes BF16 `dx[M/TP,N]`. NN and NT share the same row partition, rounding rules and workspace. All ranks must use the same layout per call.

The workspace owns the symmetric allocation, communication handle, peer pointer tables and synchronization state. `num_max_rows` and `num_max_cols` specify capacity; each call can use different M/N/K within that capacity. Fixed phase offsets allow different shapes and captured graphs to reuse the workspace sequentially. TP1 runs the native dense GEMM without communication or a symmetric-memory dependency.

C++ selects and caches tiles for each workspace. General shapes require positive M/N/K, M divisible by TP, N divisible by 16, and any positive integer local M (`M/TP`). Output shards have equal row counts; the caller handles framework token padding. Packet indices, including padded rows, must fit in int32. Blockwise K must exceed 512 and be divisible by 128; channelwise K can be any positive multiple of 32. Communication overlap is selected from tile alignment, successor work and shared-memory capacity, without a per-shape dispatch table. For TP>1, two BF16 packet phases reserve `4 * ceil(TP * packet_rows * num_max_cols / 128) * 128` bytes per rank, where `local_capacity = ceil(num_max_rows / TP)`, `R` is 4/8/16 for capacities below 8/below 16/otherwise, and `packet_rows = R * ceil((local_capacity + R - 1) / R)` includes boundary-packet padding, plus control state and the caller output.

Set the current device and initialize the default process group before obtaining workspaces collectively with the selected process group. All ranks must use matching capacities, shapes, SM budgets and call order. Serialize calls across streams. Each call and captured graph uses its explicit output, so writing another output does not overwrite earlier results. For TP>1, the BF16 output base address must be 16-byte aligned, including contiguous views with a storage offset. Outputs must not alias inputs or workspace storage. Warm up outside Graph capture and retain workspaces, inputs and outputs until pending work and captured graphs are released. Call `workspace.reset_state()` collectively outside capture before 2**31 calls.

```python
import torch
import deep_gemm

workspace = deep_gemm.get_workspace_for_gemm_reduce_scatter(torch.distributed.group.WORLD, max_m, max_n)
out = torch.empty((m // tp, n), dtype=torch.bfloat16, device="cuda")
# FP8 E4M3 data: A[M,Klocal], W[N,Klocal]; FP32 scales:
# A[M,Klocal/128], W[ceil(N/128),Klocal/128] for blockwise,
# or A[M,1], W[N,1] for channelwise.
deep_gemm.fp8_gemm_nt_reduce_scatter((a_fp8, a_scales), (w_fp8, w_scales), out, workspace=workspace)
# The same workspace can be reused sequentially with dense BF16 inputs.
deep_gemm.bf16_gemm_nt_reduce_scatter(a_bf16, w_bf16, out, workspace=workspace)
```

The [GEMM/RS test runner](tests/test_gemm_comm.py) covers all three formats,
short shards, owner and N tails, changing-input Graph replay, and workspace reuse.
Run the manual TP1/2/4/8 suite on a host with eight free M890 cards.

```bash
python tests/checkin/run_checkin.py --suite ZW-M890P-GemmRS
torchrun --standalone --nproc-per-node=2 tests/test_gemm_comm.py --benchmark --quantization all --ms 32,256,4096
```

The suite reuses persistent compile workers and the existing JIT cache.
Use `--phase compile` to prewarm or `--phase run` to run correctness directly.
The benchmark reports fused, native GEMM, PCCL RS, and combined unfused Graph
latency. Pass `--caselist` to replay recorded configurations with shared workspace
capacity. The multi-rank suite runs manually.

Set `show_log=1` to print the final transport path, tile, grid and resource use.
With `PPU_LIB_SHOW_PARAMS=1`, fused TP2/4/8 calls emit `GemmReduceScatter` cases;
`PPU_LIB_PERF_INSTRUMENT=1` adds the corresponding HGTX launch ranges.
Replay an emitted format with `torchrun --standalone --nproc-per-node=<tp> tests/run_deep_gemm.py --format='<emitted format>'`.
Here K is local and M is global. BF16 NN records include `layout:nn`. Replay restores tile/SM and BF16 warp-K settings
and rebuilds symmetric storage collectively; rank is informational. It checks
fresh random, structured and zero inputs, including Graph replay. Original input
contents, peer addresses, epoch history, process-group topology and surrounding
stream/Graph dependencies are not serialized. TP1 retains native GEMM dump/replay.
TP1 NN `GemmReduceScatter` test cases use automatic tiling and reject
explicit `configs` or `warp_k` overrides.

#### Grouped GEMMs (contiguous layout)

Unlike traditional grouped GEMMs in ACTLIZE, DeepGEMM groups only the M-axis, while N and K must remain fixed. This design is tailored for scenarios where experts in an MoE model share the same shape.

For training forward passes or inference prefilling, where each expert may process a varying number of tokens, we concatenate these tokens into a single tensor, referred to as the "contiguous" layout. Note that each expert segment must be aligned to the GEMM M block size (`get_m_alignment_for_contiguous_layout()`).

On M890, `m_grouped_bf16_gemm_nt_contiguous` and `m_grouped_bf16_gemm_nn_contiguous`
accept optional BF16 `c` with FP32 accumulation before BF16 output.
C must be contiguous and match D's shape and device. C and D must be disjoint
or exactly aliased (`c=d`). D must not overlap A, B or the grouped layout.

A and D may have different row capacities as long as both cover the grouped
rows, including per-expert padding. The GEMM leaves D's tail unchanged
even with `ensure_zero_padding=True`.
The grouped row count is `m_indices.numel()` for row IDs and `m_indices[-1]`
with `use_psum_layout=True`. Prefix sums are device int32 exclusive expert ends.
They must be nonnegative and nondecreasing, with repeated ends for empty experts.
Prefix sums require N and K divisible by 8. For automatic tile selection with
`c` in the row-ID layout, align each expert's physical row span to 256 rows.

For B of shape `[E, N, K]`, `m_grouped_bf16_gemm_nt_contiguous` accepts packed
K-major strides `(N*K, K, 1)` and MN-major strides `(N*K, 1, N)`.

For input gradients, `m_grouped_bf16_gemm_nn_contiguous(dy, w, dx, m_indices)`
uses the BF16 forward weights `w[E, K, N]` with packed strides `(K*N, N, 1)`
or `(K*N, 1, K)`. It calls
`m_grouped_bf16_gemm_nt_contiguous(dy, w.transpose(1, 2), dx, m_indices)`
without copying the weights. NN reads contiguous BF16 `dy[M, K]`, writes
contiguous BF16 `dx[M, N]` in place and returns `None`. Keep the buffers alive
until the stream finishes. On 810E, NN raises an error before dispatch.

NN follows the [upstream signature at 09e7d8e](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/gemm.hpp#L968-L973)
through `epilogue`. Only `epilogue=None` is supported. As with NT, the last
two optional arguments are `configs` and `c`.

With `PPU_LIB_SHOW_PARAMS=1`, row-ID dumps record the underlying NT call.
To replay through NN, replace the trailing period with `,layout:nn` and pass
the result to `tests/run_deep_gemm.py --format`. Prefix-sum dumps are marked
`replayable:0`.

For more information, please refer to the `m_grouped_gemm_fp8_fp8_bf16_nt_contiguous` function documentation.

#### Grouped GEMMs (nopad layout)

We provide a new Grouped GEMM mode, namely the nopad layout. When the number of tokens processed by each expert varies, by providing an index tensor that stores the token count for different experts, there is no need to align to the GEMM M block size, reducing unnecessary data movement.

For more information, please refer to the `m_grouped_gemm_fp8_fp8_bf16_nt_nopad` function documentation.

#### Grouped GEMMs (masked layout)

During the inference decoding phase, when HGGC Graph is enabled and the CPU is unaware of the number of tokens each expert receives, we support masked grouped GEMMs. By providing a mask tensor, the kernel computes only the valid portions.

Use `m_grouped_gemm_fp8_fp8_bf16_nt_masked` for this purpose and consult the relevant documentation. An example usage is to use the output of low-latency kernels from [DeepEP](https://github.com/deepseek-ai/DeepEP) as input.

For the FP4 masked GEMM, the `silu_and_mul` activation and the MXFP4 quantization that follows it can optionally be fused into the epilogue, so that MoE gemm1 writes the packed FP4 values and their E8M0 scales directly instead of a BF16 tensor that a standalone kernel has to read back. The fusion is **disabled by default**; pass an `out_scale` tensor to `deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_masked` to enable it, and interleave the gemm1 weight once with `deep_gemm.preprocess_weights_and_scales(mode=deep_gemm.PreprocessMode.MXFP4, fuse_activation=True)` beforehand. Refer to the `m_grouped_gemm_fp4_fp4_bf16_nt_masked` documentation for the tensor layouts, the `swiglu_limit` argument and the current limitations. The fused epilogue is also available on `m_grouped_gemm_fp4_fp4_bf16_nt_nopad` and `m_grouped_gemm_fp4_fp4_bf16_nt_fused`; use `activation_type="silu_and_mul_step"` for STEP-series models, which clamp `silu(gate)` from above instead of clamping the gate before silu.

The grouped FP4 GEMMs (`nopad` and `masked`) support an optional **B-swizzled epilogue** (`swizzle_b=True`) that halves store requests via coalesced b64 writes. Preprocess weights with `preprocess_weights_and_scales(mode=MXFP4, fuse_activation=False, weight=w, weight_scale=s, swizzle_b=True)`, then pass `swizzle_b=True` to every GEMM call consuming those weights. Requires N%16==0, no bias, no fused epilogue. Stacks with OverlapPrologue.

#### K-grouped GEMMs (contiguous layout)

The grouped GEMMs above group tokens along the M axis while N and K stay fixed. MoE training backward weight gradients instead reduce over each expert's own token count, so the groups vary along the K axis: every group's `a_g [K_g, M]` and `b_g [K_g, N]` slices are concatenated into `a [sumK, M]` and `b [sumK, N]`, and the kernel computes `d[g] = c[g] + a_g^T @ b_g` per group.

`deep_gemm.k_grouped_bf16_gemm_tn_contiguous` (M890) implements BF16 wgrad with FP32 output: `a [capacity_a, M]`, `b [capacity_b, N]`, and `d [G, M, N]`. Both inputs are physically contiguous; each capacity must cover `sumK = ΣK_g`, including per-group padding, and trailing capacity is ignored. Each `K_g` remains a nonnegative multiple of 128, with padded rows zeroed. `c` is required, normally `c=d` for in-place beta=1 accumulation; separate FP32 C is copied into D first. Empty groups preserve the existing output. With `use_psum_layout=False`, supply host `ks_cpu` and equivalent device int32 group lengths. With `use_psum_layout=True`, device `grouped_layout` holds exclusive group end offsets, and `ks_cpu=None` or `[]` derives lengths on device without D2H; Device-only configuration selection uses M/N and device resources rather than the unused K capacity. Custom epilogues are unsupported and `compiled_dims` only accepts `"mn"`.

For more information, please refer to the `k_grouped_bf16_gemm_tn_contiguous` function documentation.

#### K-grouped GEMMs (nopad layout)

On M890, `deep_gemm.k_grouped_bf16_gemm_tn_nopad` takes two contiguous BF16
inputs `a [capacity_a, M]` and `b [capacity_b, N]` with 128-byte-aligned
addresses. The contiguous device int32 vector `grouped_layout [G]` gives the
exclusive end of each expert's rows. Ends must be nonnegative, nondecreasing,
and bounded by both capacities. The last end gives the live row count.
Trailing capacity is ignored. Repeated ends indicate empty experts.

On PPU1.5, forward, input gradients and weight gradients share the dense BF16
mainloop. For weight gradients the scheduler passes each expert's slice of
`a` and `b` to the mainloop with `K = end - begin`. Empty experts bypass
the reduction and follow the output rules below. Packed and per-expert
weight gradients use the same CUTLASS no-pad reduction. The epilogue selects
the destination address, output precision and overwrite or addition.

The AIU bounds its reads by each expert's end and zero-fills a partial
panel in shared memory. The general compact path skips fully empty MMA
fragments. The tuned virtual-tail path keeps the padded MMA sequence and uses
zero operands in registers for a fully empty panel.

**Forward and input gradients with separate weights (M890).** Store one contiguous
BF16 `[out_features, in_features]` matrix per expert. Reuse the same device
pointer table for both calls, including experts with zero rows.

```python
weight_ptrs = torch.tensor([w.data_ptr() for w in weights], device=x.device, dtype=torch.int64)
ends = counts.cumsum(0, dtype=torch.int32)
deep_gemm.m_grouped_bf16_gemm_nt_nopad(x, weight_ptrs=weight_ptrs, out=y, ends=ends)
deep_gemm.m_grouped_bf16_gemm_nn_nopad(dy, weight_ptrs, dx, ends)
```

Use the keyword `weight_ptrs` for forward. Positional `rhs` keeps the packed
NT interface. The forward kernel computes `y_g = x_g @ weight_g.T` without
materializing a stacked or transposed weight. Both calls require input width
divisible by 64 and at least 192, and output width divisible by 128.

**Input gradients.** For contiguous BF16
`dy [T,K]` and `dx [T,N]`, use `m_grouped_bf16_gemm_nn_nopad(dy, weight_ptrs, dx, ends)`.
Each expert weight is a contiguous BF16 matrix `[K,N]` in its original
linear-layer layout. The device int64 vector contains one address per expert.
The contiguous device int32 vector gives nondecreasing exclusive row ends
ending at T. Duplicate ends encode empty experts. For T=0 all ends must be zero.
The host checks an upper bound on the tile count against the signed 32-bit
scheduler limit without reading expert counts back from the device. Keep weights, metadata and
output on one device and alive through graph replay. Use 128-byte-aligned
weights and activations, K divisible by 64 and at least 192, N divisible by 128.
The output must be disjoint from the inputs. Adjacent contiguous slices of a shared workspace are valid. The kernel selects each weight
directly from its address table and computes `dx_g = dy_g @ weight_g`.
Forward and dgrad reuse the CUTLASS grouped BF16 mainloop and compact
prefix-sum scheduler. Each tile reads its expert's weight address on the
device, so no stacked weight tensor or host read of live row counts is required.
For whole K tiles that fill the load pipeline, the mainloop issues the next
tile’s operand loads before storing the current output. Reductions with
at most 16 K tiles use the existing unrolled CUTLASS loop on this path.

For expert `g`, let `update = a_g.float().T @ b_g.float()`. All output modes
accumulate the dot product in FP32. Place every tensor and expert buffer on
the same device. Use a positive expert count `G` and positive feature widths
`M` and `N`.

The existing `k_grouped_bf16_gemm_tn_nopad(a, b, d, grouped_layout, c)`
requires FP32 C and D. It computes `d[g] = c[g] + update`. Use the following
weight-gradient APIs for BF16 or FP32 gradients:

| Function | Overwrite | Add in place | Add from a separate source |
| --- | --- | --- | --- |
| `k_grouped_bf16_wgrad_nopad` | Omit `c` | `c=d` | `c=source` |
| `k_grouped_bf16_wgrad_indirect_nopad` | Omit `c_ptrs` | `c_ptrs=d_ptrs` | Unsupported |

Omitting the source or passing `None` overwrites the gradient, including
zeroing empty experts. To preserve previous microbatches, pass the destination
as the source. For indirect addition, reuse the same pointer-table tensor.
A different table is rejected without reading addresses back to the host.
Packed output can also read a separate source, which is copied for empty
experts. BF16 rounds the update to BF16
before adding. Packed output must be contiguous and disjoint from operands and
expert ends. C may alias D exactly or be disjoint and must match its shape,
device and dtype. Avoid lazy negative destinations.

Packed FP32 accumulation supports feature widths divisible by 8. Other modes
require multiples of 64 and `G * M * N <= 2**31 - 1`. Align packed overwrite
and BF16 destinations to 16 bytes and separate BF16 addends to 8 bytes.

```python
wgrad = deep_gemm.k_grouped_bf16_wgrad_nopad
ends = counts.cumsum(0, dtype=torch.int32)
wgrad(dy, x, main_grad, ends)  # First microbatch
wgrad(next_dy, next_x, main_grad, next_ends, c=main_grad)
wgrad(dy, x, out, ends, c=source)  # Read a separate addend
```

Profiling records use `output_mode:overwrite`, `output_mode:alias` or
`output_mode:separate` to restore the relationship between C and D.
Indirect records retain the operator name and set `replayable:0` because
the dump cannot recreate device addresses.

**Separate expert buffers.** The descriptor supplies only shape, device and
dtype. Each expert buffer must be contiguous, row-major and disjoint from the
others, the inputs, the expert ends and the address table. Align BF16 buffers
to 16 bytes and FP32 buffers to 128 bytes. Direct FP32 overwrite uses the
existing K-grouped epilogue. FP32 accumulation stages the old gradient in
shared memory. BF16 uses packed vector stores.

On PPU1.5, tall FC2 gradients with separate FP32 buffers can use the same
wide output tile as packed accumulation. For a 640-column projection the
device checks the last expert end against the live-row threshold. Two
launches are recorded, but only one runs the reduction. Changing expert ends
during graph replay requires no host read or synchronization.
For ACU, run the single-launch 256 × 256 BF16 and dual-launch 2560 × 640
FP32 check-in cases with accuracy disabled. The reported time and cycle
count include both launches in the second case, even when one exits early.

```python
# main_grads holds one FP32 gradient tensor per expert in routing order.
descriptor = main_grads[0].expand(len(main_grads), dy.shape[1], x.shape[1])
d_ptrs = torch.tensor([grad.data_ptr() for grad in main_grads],
                      dtype=torch.int64, device=dy.device)
# Replace stale values, including gradients for experts with no tokens.
indirect = deep_gemm.k_grouped_bf16_wgrad_indirect_nopad
indirect(dy, x, descriptor, ends, d_ptrs=d_ptrs)
# Add the following microbatch to the same FP32 expert gradients.
indirect(next_dy, next_x, descriptor, next_ends, d_ptrs=d_ptrs, c_ptrs=d_ptrs)
```

The binding checks that `d_ptrs` is a contiguous device int64 vector of
length `G`. The caller must validate the addresses and keep the table and
all referenced buffers alive until the last GPU operation completes,
including graph replays. Refresh the addresses when buffers move. For a
captured graph, update the table in place before replay so its address stays
stable.

On M890P (SDK 2.2), direct FP32 overwrite reduced the sum of the median
latencies on eight routed FC1/FC2 captures from 15.13 to 13.90 ms compared
with clearing the buffers and then accumulating. The check used 16 timing
samples of 16 calls each. Validation also covered empty experts, nonzero
destinations, graph replay and BF16 forward/input gradients with shared
expert addresses. These are kernel measurements.

With `PPU_LIB_SHOW_PARAMS=1`, an eager launch with a contiguous destination
on the configured dump device emits a `KGroupedNopad` case with expert
lengths, total `k`, input capacities, and output mode. Pass the case to
`tests/run_deep_gemm.py --format` or use it in a check-in list. When the
profiler cannot read the expert ends during graph capture, it marks the
record `replayable:0`. The replay format does not represent `d_ptrs` calls.

#### Fused MoE (with implicit permute)

Unlike the standalone grouped GEMM layouts above (which expect tokens to already be routed and grouped per expert), the fused MoE path takes raw MoE routing results (`topk_ids`) and fuses the token permutation, per-expert block alignment, and grouped GEMM into a single flow. The "with implicit permute" naming distinguishes it from a plain grouped MoE GEMM: the permutation from token order to expert-grouped order is computed and applied inside these kernels, so no separate gather/scatter step is required.

First call `deep_gemm.moe_align_block_size` with the LHS/RHS inputs and `topk_ids` to compute the block-aligned scheduling metadata (`m_rows`, `expert_ids_and_cumsum`, `sorted_token_ids`, `aligned_num_m_blocks`) together with the inverse permutation (`inv_perm`), the per-token expert indices (`m_indices`), and the auto-selected GEMM config. Then feed this metadata into one of the fused grouped GEMM kernels according to the input precision:

- `deep_gemm.m_grouped_gemm_bf16_bf16_bf16_nt_fused`: fused MoE grouped GEMM with BF16 LHS/RHS and BF16 output.
- `deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_fused`: fused MoE grouped GEMM with FP8 LHS/RHS (with scales) and BF16 output; supports both per-channel and blockwise quantization.
- `deep_gemm.m_grouped_gemm_int8_int8_bf16_nt_fused`: fused MoE grouped GEMM with INT8 LHS/RHS (with per-channel scales) and BF16 output.
- `deep_gemm.m_grouped_gemm_fp4_fp4_bf16_nt_fused`: fused MoE grouped GEMM with FP4 (mxfp4) LHS/RHS (with scales) and BF16 output. Note that this path expects the **LHS scale (SFA) in uint16 K-major layout**, that is a plain contiguous `(num_token, ceil_div(k // 32, 2))` uint16 tensor, rather than the uint16 M-major layout produced by `preprocess_mxfp4_scales` that the masked/nopad/dense FP4 interfaces expect; the RHS scale (SFB) stays MN-major. To build it, pad the `ceil_div(k, 32)` uint8 E8M0 scales to an even count along K and then view them as uint16; passing a `preprocess_mxfp4_scales` output as SFA here will fail the contiguity assertion. When `out_scale` is provided to `m_grouped_gemm_fp4_fp4_bf16_nt_fused`, also pass `enable_act_and_quant_fusing=True` to `moe_align_block_size`, so that its auto-selected config satisfies the fused epilogue requirements.
- `deep_gemm.m_grouped_gemm_fp8_fp4_bf16_nt_fused`: fused routing gather with per-row E4M3 activations, group-32 MXFP4 weights, and BF16 output on M890.
- `deep_gemm.m_grouped_gemm_w4a16_fused`: fused MoE grouped GEMM with 4-bit group-quantized weights and BF16 activation (W4A16), producing BF16 output.

The W4A16 NoPad, Masked, and Fused APIs require an 8-byte-aligned BF16 output address.

`moe_align_block_size` does not guarantee stable route ordering within an expert, even for identical inputs. Use the routing metadata from the same align invocation together, and use its `inv_perm` to map the corresponding grouped outputs back to the original route slots. Do not mix `sorted_token_ids` from one invocation with `inv_perm` or other routing metadata from another. This also applies to CUDA Graph replay: consume the metadata produced by the current execution rather than assuming the ordering matches a previous replay.

For more information, please refer to the `moe_align_block_size` and `m_grouped_gemm_*_nt_fused` function documentation.

#### W4A8 dense and MoE GEMMs (M890)

The W4A8 implementation accepts per-row E4M3 activations and group-32
MXFP4 E2M1 weights.
The kernel dequantizes weights to E5M2 using FP4 MMA, performs E4M3 x E5M2
MMA, accumulates in FP32, and writes BF16. It supports these layouts:

| API | Activation / row-scale shape | Output shape |
| :--- | :--- | :--- |
| `fp8_fp4_gemm_nt` (alias `gemm_fp8_fp4_bf16_nt`) | `[M,K]` / `[M,1]`, dense | `[M,N]` |
| `m_grouped_gemm_fp8_fp4_bf16_nt_nopad` | `[M,K]` / `[M,1]`, grouped by expert | `[M,N]` |
| `m_grouped_gemm_fp8_fp4_bf16_nt_masked` | `[E,T,K]` / `[E,T,1]` | `[E,T,N]`, valid rows only |
| `m_grouped_gemm_fp8_fp4_bf16_nt_fused` | `[num_token,K]` / `[num_token,1]`, original token order | `[num_token*topk,N]`, grouped by expert |

Activation scales are FP32. Dense weights are naturally packed uint8 `[N,K/2]`
with raw uint8 E8M0 scales `[N,K/32]`. Grouped weights use `[E,N,K/2]`
(even K elements in the low nibble), with raw uint8 E8M0 scales
`[E,N,K/32]`. `N % 64 == 0` and `K % 128 == 0` are required; arbitrary
N/K padding is not performed. GEMM operands and metadata must be contiguous
on the same PPU device; routing/count metadata uses int32.

Weight preprocessing is performed once during model initialization. The
function returns a tuple containing the processed weights, rearranged
scales, and a scalar `weight_inv_scale`.
It applies a common power-of-two shift to bring weight-scale exponents into
`[114,140]` when necessary. Exponent codes 0 and 255, and exponent ranges
spanning more than 26, are rejected. The returned inverse must be applied
exactly once per GEMM. Either fold it into the activation row scales or pass
it as the optional scalar `inv_scale` to any W4FA8 GEMM API.
`inv_scale` must be finite and positive; its default value of `1.0` skips
the extra multiplication. The E4M3 codes remain unchanged:

```python
import deep_gemm as dg

# packed_weight and raw_weight_scale are checkpoint tensors described above.
_, weight_scale, weight_inv_scale = dg.preprocess_weights_and_scales(
    dg.PreprocessMode.W4A8_MXFP4_MMA, False, weight_scale=raw_weight_scale)
lhs = (a_e4m3, row_scale)
rhs = (packed_weight, weight_scale)
config, rows, experts, tokens, aligned, inv_perm, m_indices = dg.moe_align_block_size(
    a_e4m3, packed_weight, topk_ids)
dg.m_grouped_gemm_fp8_fp4_bf16_nt_fused(
    lhs, rhs, out, rows, experts, tokens, aligned, config,
    inv_scale=weight_inv_scale)
```

For dense NT GEMM, preprocessing preserves the two-dimensional weight layout:

```python
rhs = dg.preprocess_weights_and_scales(
    dg.PreprocessMode.W4A8_MXFP4_MMA, False, packed_weight, raw_weight_scale)
dg.fp8_fp4_gemm_nt((a_e4m3, row_scale), rhs[:2], out, inv_scale=rhs[2])
```

The fused path gathers activations and their scales with the same token
index. Its output already uses the grouped, unpadded row order consumed by
nopad. The fused interface integrates routing gather with GEMM execution. Weight
preprocessing uses `fuse_activation=False` to preserve concatenated
gate/up rows. Activation
and top-k combine remain separate operations.

Nopad accepts per-row expert `m_indices` and optional per-expert `m_rows`;
rows must already be grouped by expert. Masked accepts device-side
`masked_m` counts and an `expected_m` scheduling hint. Computation is
restricted to the valid rows specified by `masked_m`. Dense/nopad/masked select configurations internally unless
an explicit config tuple is supplied. The fused config comes from
`moe_align_block_size`. The existing nine-element config format is unchanged:
`(num_sms, block_m, block_n, block_k, warp_m, warp_n, warp_k, stages, n_expand)`.
Native tile selection and streamed execution policies are handled internally
by the C++ runtime. For explicit streamed Dense/NoPad/Fused execution, use
`(dg.get_num_sms(), 256, 256, 128, 64, 64, 128, 4, 1)`.
Streamed execution supports one or more experts, including dense GEMM, on PPU1.5.
Subject to device, layout and workspace limits, automatic streamed execution
requires at least 512 rows per expert on average when `K >= 2048` and
`ceil(N / 256) * (K / 128) >= 128`, or 1024 rows otherwise.
It also requires enough M/N tiles in an expert chunk to fill one device wave;
smaller workloads retain native execution. Each decoded-weight buffer is bounded
by 384 MiB; a single-part plan allocates one buffer, and multi-part plans use two.
When a single expert requires N slices to fit that budget, automatic streamed
execution requires at least 1024 rows to amortize the additional decoding launches.
Set `show_log=1` to print the selected tile, resources and streamed execution plan.
Before graph capture, warm up the selected configuration and unit/non-unit
`inv_scale` variant on the capture stream.
Run `python tests/test_w4a8.py` for correctness coverage.

For standard MXFP4 GEMM weights, use
`preprocess_weights_and_scales(PreprocessMode.MXFP4, False, weight, weight_scale)`.
This preserves packed weights and prepares uint16 M/N-major scales; setting
`fuse_activation=True` additionally interleaves gate/up weights and scales.
The legacy `preprocess_mxfp4_scales(scale)` and
`preprocess_mxfp4_weight_for_act_and_quant_fusing(weight, weight_scale)`
remain available as deprecated compatibility aliases. The scale-only alias
also supports activation and reference scale conversion. Fused GEMM activation
input scales retain their separate K-major layout requirement.
For `MXFP4` and `W4A8_MXFP4_MMA` with `fuse_activation=False`,
`weight` defaults to `None`. Pass `weight_scale=...` to prepare scales alone;
the first result is then `None`. W4A8 also returns `weight_inv_scale` and derives
E/N/K alignment from the raw `[E,N,K/32]` scales, or `[N,K/32]` for dense GEMM. Supplying a weight tensor
preserves the existing return format; W4A8 also checks its shape against the scales. Fusion and other
weight modes still require weights; all supported modes require scales.

**W4A16 migration from 2.0.0:**
`m_grouped_gemm_w4a16_{nopad,masked,fused}` no longer accept
`fp4_use_bf16_scale`, including an explicit `False`. The MXFP4 weight path
with BF16 scales has also been removed. For MXFP4 weights with E8M0 scales,
use `PreprocessMode.W4A16_MXFP4` or `W4A16_MXFP4_MMA`; for INT4 weights
with BF16 scales, use `PreprocessMode.W4A16_INT4`. These modes require
`fuse_activation=False`. Existing MXFP4-with-BF16-scale data must be
converted to a supported quantization format and layout before use;
removing the keyword alone is insufficient. See the
[preprocessing implementation](csrc/jit_kernels/heuristics/ppu0010/common_preprocess.hpp)
for the required weight and scale layouts.

#### NVFP4 W4A8 GEMMs (M890)

`gemm_fp8_nvfp4_bf16_nt` and
`m_grouped_gemm_fp8_nvfp4_bf16_nt_{nopad,masked,fused}` accept E4M3
activations and NVFP4 weights with native K16 E4M3 scales, and write BF16.
They support optional FP32 global and per-channel or 128x128 outer weight scales.

For every layout, callers explicitly select `execution='fused'` (the default,
decode weights inside GEMM) or `execution='dequantize'` (decode each call into
a caller-owned FP8 workspace, then run FP8 GEMM). The `_fused` API suffix
selects routing gather independently of this choice.

See the [NVFP4 W4A8 API guide](docs/api/nvfp4_w4a8.md) for operand layouts,
scale normalization, preprocessing, execution constraints and calling examples,
and the [W4A8 test guide](tests/README.MD#w4a8-correctness-and-performance-tests)
for accuracy and performance reproduction.

#### A8W4 INT8 MoE GEMMs

The A8W4 INT8 path accepts INT8 activations with FP32 per-token scales and portable packed signed-INT4 weights with FP32 per-channel scales, and writes BF16. It runs on Zhenwu 610 / 610E / 810 / 810E (PPU001) and supports the grouped nopad and masked expert layouts:

| API | Activation / row-scale shape | Weight / weight-scale shape | Output shape |
| :--- | :--- | :--- | :--- |
| `m_grouped_gemm_int8_int4_bf16_nt_nopad` | `[M,K]` / `[M,1]`, grouped by expert | `[E,N,K/2]` / `[E,N,1]` | `[M,N]` |
| `m_grouped_gemm_int8_int4_bf16_nt_masked` | `[E,T,K]` / `[E,T,1]` | `[E,N,K/2]` / `[E,N,1]` | `[E,T,N]`, valid rows only |

The kernel converts the packed INT4 weights to INT8 in-register, runs INT8 x INT8 MMA with INT32 accumulation, and scales each result by the per-token activation scale and the per-channel weight scale (both FP32) before writing BF16. Activations are `torch.int8`; weights use portable packed signed-INT4 `torch.uint8` storage `[E,N,K/2]` (two INT4 values per byte); all scales are FP32. `K % 32 == 0` and `N % 8 == 0` are required, and all operands and metadata must be contiguous on the same PPU device.

Weight preprocessing runs once during model initialization. The checkpoint stores the portable packed signed-INT4 weight; call `preprocess_a8w4_weight` after loading to apply the device-specific permutation before passing it as the GEMM `b` operand. The FP32 per-channel weight scales `[E,N,1]` are used as-is and are not preprocessed:

```python
import deep_gemm as dg

# packed_int4_weight is the checkpoint tensor [E, N, K/2] (torch.uint8).
weight = dg.preprocess_a8w4_weight(packed_int4_weight)
lhs = (a_int8, a_scale)       # masked: [E,T,K] int8 / [E,T,1] fp32
rhs = (weight, weight_scale)  # [E,N,K/2] uint8 / [E,N,1] fp32
# Masked returns (block_m, ceil_div(n, block_n)) and computes only the masked_m valid rows.
block_m, n_blocks = dg.m_grouped_gemm_int8_int4_bf16_nt_masked(
    lhs, rhs, out, masked_m, expected_m)
```

Masked/nopad follow the standard grouped GEMM argument semantics described above (`masked_m`/`expected_m`, `m_indices`/`m_rows`, internal `configs` selection); masked additionally supports optional SBO overlap (`enable_sbo_overlap` + `signal`). For correctness coverage, run `tests/run_deep_gemm.py` with `data_type:w4a8_int8`, or the `w4a8_int8` entries in `tests/deepgemm.caselist`.

#### Standalone gated activation (810E and M890)

The interfaces are `activation_and_mul(activation_mode, quant_mode, input, *, ...)`
and `activation_and_mul_masked(activation_mode, quant_mode, input, masked_m, *, ...)`.
Both modes are required. `ActivationMode` selects `SILU`, `SITU`, `SILU_STEP`
or `SILU_OAI`. `QuantMode` selects the output type. 810E supports `BF16` and
`INT8_CHANNEL` for all four activations. M890 supports all modes below.
Input is contiguous BF16 `[...,2*N]` in concatenated `[gate,up]` order.

| Mode | Output | Scales / constraints |
| :--- | :--- | :--- |
| `BF16` | BF16 tensor | No scale |
| `FP8_CHANNEL` | E4M3 tensor | FP32 per-row `[...,1]` |
| `INT8_CHANNEL` | Signed INT8 tensor | FP32 per-token `[...,1]` |
| `FP8_BLOCK` | E4M3 tensor | FP32 group-128 `[...,N/128]` (N divisible by 128) |
| `MXFP4` | Packed E2M1 uint8 `[...,N/2]` | Group-32 E8M0 (even N) |
| `MXFP8` | E4M3 tensor | Natural uint8 group-32 E8M0 `[...,ceil(N/32)]` |

BF16 mode returns one tensor. All quantized modes return `(values, scales)`.
MXFP4 defaults to `reorder_scale=True`, producing uint16 M-major scales
with logical `[M,ceil(N/64)]` or `[E,T,ceil(N/64)]` shape. This view may be
non-contiguous and should be passed directly to the matching GEMM.
The default reordered MXFP4 mode requires rank-2 or rank-3 input.
`reorder_scale=False` instead returns natural uint8
`[...,ceil(N/32)]` scales. This option is only accepted for MXFP4.
FP8-block dense scales are contiguous. Masked scales use an M-major
`[E,T,N/128]` view backed by `[E,N/128,align(T,4)]` storage, with invalid
and padding scale rows zeroed.

```python
import deep_gemm as dg

A, Q = dg.ActivationMode, dg.QuantMode
q, scale = dg.activation_and_mul(A.SILU_OAI, Q.INT8_CHANNEL, gate_up)
masked_bf16 = dg.activation_and_mul_masked(
    A.SILU_STEP, Q.BF16, expert_gate_up, masked_m, expected_m=expected_m)

# M890 only
fp8, block_scale = dg.activation_and_mul(
    A.SILU_STEP, Q.FP8_BLOCK, gate_up, swiglu_limit=2.1, route_ids=route_ids)
q, row_scale = dg.activation_and_mul(
    A.SITU, Q.FP8_CHANNEL, gate_up, beta=4.0, linear_beta=25.0,
    weight_inv_scale=down_inv)
```

Masked input has shape `[E,T,2*N]`. A contiguous device int32 `masked_m`
of shape `[E]` gives the valid row count per expert. Optional `expected_m`
is a scheduling hint and never truncates valid rows.
Dense input accepts optional contiguous device int32 `route_ids` with one
entry per row. Negative IDs skip the row and leave its outputs unspecified.

SiLU computes `gate * sigmoid(gate) * up`. A positive `swiglu_limit` clamps
gate from above and up on both sides, with BF16 clamp boundaries.
`SILU_STEP` clamps `SiLU(gate)` instead of gate. `SILU_OAI` uses the SiLU
input clamps and computes `gate * sigmoid(activation_alpha * gate) * (up + 1)`.
Only `SILU_OAI` accepts `activation_alpha` (default 1.702). For these three
modes, `None` or zero disables clipping.

SiTU uses `beta*tanh(gate/beta)*sigmoid(gate)` for the gate and optionally
`linear_beta*tanh(up/linear_beta)` for up. Required `beta` and optional
`linear_beta` must be positive and finite.

Quantization uses the FP32 activation directly. Only `FP8_CHANNEL` supports
a non-unit `weight_inv_scale`, which multiplies the returned scale without
changing the quantized values.

#### DSA and AVG indexer logits

Non-paged and paged DSA indexers support legacy INT8/FP8 and MXFP4 inputs.
On M890, FP8 supports H8/H32/H64 with D64/D128 and FP32 weights/logits;
INT8 accepts BF16 or FP32 weights and returns the same logits dtype. New
`fp8_fp4_*mqa_logits` weighted entry points support MXFP4 only, with BF16
weights/logits. Weighted paged calls require `next_n=1` and support page
size 32 or any positive multiple of 64 on M890, including 256/512/1024.
M890 AVG supports the same sizes, plus 16 for FP8 H4 and MXFP4 H4/H8.
810E rejects page32 due to an actlize TSM addressing issue;
use a positive multiple of 64.

For weighted paged FP8 on M890, pass matching request `indices` to metadata
and logits to enable grouped scheduling for H8/H32/H64. With `indices=None`,
each query runs independently. H8/H32 can reuse KV loads across consecutive
queries in a request. H64 keeps single-query tiles. Weighted MXFP4 requires
`indices` and can also reuse KV loads. Rows in a group share a KV page
mapping and keep their own context lengths. Regenerate metadata with the current
indices and contexts, including inside CUDA Graph capture when those inputs
change on replay. See the [Indexer API guide](docs/api/indexer.md#paged-dsa-indexer)
for the flattened Q layout and per-request KV/context requirements.

AVG indexers use no weights and retain paged `next_n=1–6`.
MXFP4 AVG supports 4 or 8 Q heads with fixed BF16 output; its entry points
no longer accept `logits_dtype`. FP8 AVG supports 4 heads and retains
`logits_dtype` selection (BF16 by default, or FP32) through the FP8-only APIs.
On M890, `fp8_paged_mqa_avg_logits` accepts either scaled byte-packed
pages or unscaled `torch.float8_e4m3fn` pages shaped `[pages,P,1,D]`.
Non-paged AVG requires a positive `max_seqlen_k`. The paged
`fp8_fp4` AVG entry point accepts MXFP4 only; ordinary FP8 uses the separate
FP8 entry point. All AVG entry points omit `clean_logits`. 810E also provides
`int8_mqa_avg_logits` and `int8_paged_mqa_avg_logits` for H4/H8 with
explicit per-Q/head FP32 quantization scales and BF16 output.

Logits outside valid windows are unspecified and require caller-side masking
or valid candidate bounds for top-k. For paged scheduling on both PPU0010/PPU0015, callers must pass
`metadata_extra=(N,H,D,qk_dtype)` using logical D. On M890, `torch.int8`
means MXFP4; on 810E it means INT8. True INT8 indexer APIs are 810E-only
and reject calls on M890. For non-paged
calls, positive `max_seqlen_k` selects compressed relative columns and can
reduce memory usage.

See the [indexer API guide](docs/api/indexer.md) for all signatures, dtype
and layout contracts, metadata generation, top-k coordinate mapping and
recommended 810E/M890 integration settings.

#### Sparse MQA logits (Zhenwu M890 / 810E)

Sparse MQA computes indexer logits only for selected KV blocks, for both
prefill and paged decode. On M890, the `fp8_fp4` APIs support **MXFP4
only**, with **32 heads** and
**head dimension 128**. Build metadata with the matching helper before
calling the logits kernel:

| Layout | Metadata API | Logits API | Packed Q / Q scale shapes |
| :--- | :--- | :--- | :--- |
| Non-paged | `get_sparse_mqa_logits_metadata` | `fp8_fp4_sparse_mqa_logits` | `[T,32,64]` / `[T,32]` |
| Paged | `get_paged_sparse_mqa_logits_metadata` | `fp8_fp4_paged_sparse_mqa_logits` | `[T,1,32,64]` / `[T,1,32]` |

Here `T` is the number of query tokens. Q stores packed MXFP4 codes in
contiguous int8 tensors, and Q scales pack the E8M0 bytes into contiguous
int32 tensors. Paged decode requires `next_n=1`. Per-token head weights
are contiguous BF16 `[T,32]`.

`sparse_block_kv` is **8 or 16**, and `num_max_sparse_blocks` must be a
positive multiple of 4, at most 4096. The selected KV block indices are
contiguous int32 `[T,num_max_sparse_blocks]`, with a strictly increasing
valid prefix in each row. Paged MXFP4 sparse MQA requires a positive `page_kv`
that is a multiple of `sparse_block_kv`; its fused uint8 KV cache has shape
`[num_pages,page_kv,1,68]`. Both paged sparse formats accept a 128-byte-aligned
page stride. Their shared metadata builder accepts contiguous `[T]` and `[T,1]`
context lengths, and page tables with column stride 1 and optional row padding.

The MXFP4 output is BF16 with shape
`[T,num_max_sparse_blocks*sparse_block_kv]`, with an aligned physical row stride.
Logical columns are compacted by selected block slot:
`column = slot*sparse_block_kv + token_in_block`, rather than absolute KV
token position. Allocation padding is not exposed as logical columns.

On 810E, `int8_sparse_mqa_logits` and `int8_paged_sparse_mqa_logits` add
INT8 support with the same metadata helpers, head count and head dimension.
Q scales are folded into BF16 weights; K scales are per-token FP32.
Its paged cache has shape `[num_pages,page_kv,1,132]`, with K bytes followed
by FP32 scales within each page; see the API guide for packing and padding.
INT8 output includes padding columns up to a multiple of 512; callers must
mask invalid candidates and padding before top-k. Both formats require
16-byte-aligned compute input base addresses.

See the [indexer API guide](docs/api/indexer.md) for metadata and layout
requirements and [attention tests](tests/test_attention.py) for supported
cases.

#### Mega Gate

`deep_gemm.bf16_mega_gate` fuses the BF16 routing GEMM and MoE routing
on Zhenwu 810E and 890P.
Given BF16 tokens `x [T, H]` and expert weights `weight [E, H]`, it
computes `x @ weight.T` with FP32 accumulation, applies the selected scoring function, and
selects the top-K experts using the scores plus optional bias. The selected
unbiased scores are normalized and scaled to produce routing weights; expert
indices can optionally be mapped from logical to physical IDs.

Three scoring functions are supported: `scoring_func="sqrtsoftplus"` (default),
which applies `sqrt(softplus(x))`, `scoring_func="sigmoid"`, and
`scoring_func="softmax"`. If sigmoid scores round to the same FP32 value and
their biases are equal, the smaller expert ID wins. For `softmax`, unbiased
routing ranks directly on FP32 logits and normalizes over the selected K logits,
whereas biased routing computes full-row FP32 softmax before adding bias and
ranking (so explicit all-zero bias can differ on underflowed FP32 ties). All
three scoring modes use the same BF16 GEMM backend.

The outputs are INT64 indices and FP32 weights, each shaped `[T, K]`. When
shared experts are included as routed experts, each output is `[T, K + S]`,
where `S` is the number of shared experts. See the [API guide](docs/api/mega_gate.md)
for arguments and constraints, the [API definition](csrc/apis/mega_gate.hpp),
and [the tests](tests/test_mega_gate.py) for examples.

#### Mega MoE

MegaMoE combines expert-parallel dispatch, two expert GEMMs, gated activation
and reduction on PPU. Allocate the symmetric buffer and transform the local
weights once, then run pre-dispatch and forward for each batch. The following
example uses MXFP4 (W4A4). Both `mma_type="fp4xfp4"` and
`mma_type="mxfp4xmxfp4"` select this backend. Workspaces store the canonical
name `fp4xfp4`; either spelling can be used for pre-dispatch, including with
a workspace created using the other spelling.

Enqueue pre-dispatch and compute for each MegaMoE invocation on the same stream.
Concurrent MegaMoE invocations on different streams on the same device are
unsupported, even with separate symmetric workspaces. When switching streams,
order the next invocation after the previous one completes. This also applies
to Graph replay.

```python
import torch
import deep_gemm

buffer = deep_gemm.get_symm_buffer_for_mega_moe(
    group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
    mma_type="fp4xfp4")
l1_weights, l2_weights = deep_gemm.transform_weights_for_mega_moe(
    (w13_fp4, w13_scales), (w2_fp4, w2_scales))

# Pass BF16 inputs, int32 or int64 routing IDs, and float32 routing weights.
output = torch.empty_like(hidden_states)
deep_gemm.mega_moe_pre_dispatch(
    hidden_states, topk_ids, topk_weights,
    buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
    num_tokens=hidden_states.shape[0], group_size=32, mma_type="fp4xfp4")
deep_gemm.fp4_fp4_mega_moe(output, l1_weights, l2_weights, buffer)
```

For UltraEP, pass `l1_weights_replicas` and `l2_weights_replicas` together.

See [test_mega_moe.py](tests/test_mega_moe.py) for a complete example.

##### FP8, W4A8 and W4A16 MegaMoE

These backends follow the same complete-call and workspace ownership contract.
`intermediate_hidden` always means the activated width I. Routing weights are
supplied once through `topk_weights` and applied once in the final BF16 combine.
Shared experts remain outside the routed pipeline; `num_shared_experts` must be 0.

All precisions use `SymmBuffer` or `get_symm_buffer_for_mega_moe` for workspace
allocation. Select the mode below; FP8 additionally distinguishes scale granularity
with `quantization` (channelwise by default). These backends require PPU1.5.

| Backend | Compute | Workspace mode | Activation | EP limit |
|---|---|---|---|---|
| FP8 channelwise | `fp8_fp8_mega_moe` | `mma_type="fp8xfp8", quantization="channelwise"` | SwiGLU, STEP, SwiGLU-OAI, SiTU | 64 |
| FP8 blockwise | `fp8_fp8_mega_moe` | `mma_type="fp8xfp8", quantization="blockwise"` | SwiGLU, STEP, SwiGLU-OAI, SiTU | 64 |
| E4M3 x MXFP4 | `fp8_fp4_mega_moe` | `mma_type="fp8xfp4"` | SwiGLU, STEP, SwiGLU-OAI, SiTU | 64 |
| BF16 x MXFP4 | `bf16_fp4_mega_moe` | `mma_type="bf16xfp4"` | SwiGLU, STEP, SwiGLU-OAI, SiTU | 64 |

The four backends in the table use FP32 GEMM1 accumulation and FP32 gated activation.
Sigmoid and tanh always use the native PPU instructions, including when
`fast_math=False`. W4A8 and channelwise FP8 round the activation result to BF16
scratch before a separate FP32 row quantizer emits E4M3 values and one FP32
scale per row. FP4 and blockwise FP8 keep FP32 values through fused activation
quantization, producing group32 E8M0 and group128 FP32 scales respectively.
W4A16 converts only the final activation result to BF16 for GEMM2. Existing clamp
boundary conventions and quantization granularities are preserved.

H is divisible by 256 and I by 128. FP8 and W4A8 support at most 128 physical experts
per rank; W4A16 supports at most 127. Capacity is positive and below 2^24;
top-k is 1–16 and no larger than the expert count. `num_experts` counts global
physical expert slots, including replicas, and is divisible by EP. Valid expert
IDs are in `[0, num_experts)` and distinct within each token; use `-1` for masked
slots, which may repeat. All ranks, including empty ranks, call in the same
order. Run MegaMoE forwards serially per device and reuse each workspace on one
stream. Graph replay may update inputs and routes in place without changing shapes. The
activation is selected by each complete compute call, and the same workspace
can be reused across activations supported by its precision. The library
recycles dispatch counts and applies routing weights exactly once,
skipping zero-weight or invalid slots before reading combine storage. All routed
backends share the 64-rank peer-address capacity of `SymmBuffer`; see the tests
for model-specific EP coverage.
Separate master/replica pairs use the same keyword arguments and physical slot
ordering as W4A4. Transform each bank separately before use.

The examples below are independent: initialize `group` and select the local
device first. Each uses contiguous BF16 `x` of shape `[T,H]`, routing IDs and
FP32 weights of shape `[T,topk]`, and a BF16 output `y` of shape `[T,H]`.
Pass exactly T input rows to pre-dispatch and use the same T for compute.
Each raw L1/L2 argument is a `(weight, scale)` pair in the layouts below.

```python
import torch
import deep_gemm as dg

# Raw FP8 weights: [E,2I,H] and [E,H,I], with the scales described below.
l1, l2 = dg.transform_weights_for_fp8_mega_moe(raw_l1, raw_l2, quantization="channelwise")
workspace = dg.get_symm_buffer_for_mega_moe(
    group, num_experts=256, num_max_tokens_per_rank=4096,
    num_topk=8, hidden=6144, intermediate_hidden=2048,
    mma_type="fp8xfp8", quantization="channelwise", activation="swiglu")
y = torch.empty_like(x)
dg.mega_moe_pre_dispatch(
    x, topk_ids, topk_weights,
    workspace.x, workspace.x_sf, workspace.topk_idx, workspace.topk_weights,
    num_tokens=x.shape[0], mma_type=workspace.mma_type)
dg.fp8_fp8_mega_moe(y, l1, l2, workspace, activation="swiglu")
```

```python
# Raw W4A16 weights are packed MXFP4 with raw group-32 UE8M0 scales.
l1, l2 = dg.transform_weights_for_w4a16_mega_moe(raw_l1_w4, raw_l2_w4)
workspace = dg.get_symm_buffer_for_mega_moe(
    group, num_experts=896, num_max_tokens_per_rank=4096,
    num_topk=16, hidden=3584, intermediate_hidden=3072,
    mma_type="bf16xfp4", activation="situ")
y = torch.empty_like(x)
dg.mega_moe_pre_dispatch(
    x, topk_ids, topk_weights,
    workspace.x, workspace.x_sf, workspace.topk_idx, workspace.topk_weights,
    num_tokens=x.shape[0], mma_type=workspace.mma_type)
dg.bf16_fp4_mega_moe(y, l1, l2, workspace, activation="situ")
```

```python
# W4A8 uses the common workspace entry point; I remains the activated width.
l1, l2 = dg.transform_weights_for_w4a8_mega_moe(raw_l1_w4, raw_l2_w4)
workspace = dg.SymmBuffer(
    group, num_experts=896, num_max_tokens_per_rank=4096,
    num_topk=16, hidden=3584, intermediate_hidden=3072,
    mma_type="fp8xfp4", activation="situ")
y = torch.empty_like(x)
dg.mega_moe_pre_dispatch(
    x, topk_ids, topk_weights,
    workspace.x, workspace.x_sf, workspace.topk_idx, workspace.topk_weights,
    num_tokens=x.shape[0], mma_type=workspace.mma_type)
dg.fp8_fp4_mega_moe(y, l1, l2, workspace, activation="situ")
```

FP8 weights are contiguous E4M3 `[E,N,K]`. Channelwise FP32 scales are
`[E,N,1]`; blockwise scales are `[E,N/128,K/128]`. The transform interleaves
GEMM1 gate/up rows in groups of eight or 128 respectively, including their
scales, without requantization. In these weight shapes, E is the number of
local experts in the bank, N the output width, and K the input width. All raw
weights and scales must be contiguous and on the same device.

W4A16 and W4A8 take uint8-packed MXFP4 weights `[E,2I,H/2]` and `[E,H,I/2]`,
with raw uint8 UE8M0 group-32 scales `[E,2I,H/32]` and `[E,H,I/32]`.
GEMM1 raw rows contain all gate rows followed by all up rows. The W4A16
transform interleaves gate/up rows in groups of eight and packs its scale layout.
W4A8 uses the same raw MXFP4 inputs, transformed with
`transform_weights_for_w4a8_mega_moe`. Each returned bank is
`(packed_weight, packed_scale, weight_inv_scale)`: the scalar compensates
load-time exponent rebasing and is independent of routing weights and input
scales. Prepare separately allocated master/replica banks independently; their
inverse scales may differ. W4A8 scale exponents follow the
[ordinary W4A8 preprocessing requirements](#w4a8-dense-and-moe-gemms-m890).
FP8, W4A8 and W4A16 `base` aliases support different shapes within the allocation
and routing capacities, with the same mode, quantization, group and device.
Create aliases before use or capture. Treat all aliases as one workspace for
stream and cross-rank ordering, including Graph replay.
W4A8 input and activated output use rowwise E4M3 quantization, as for FP8
channelwise, with the chosen activation fused into GEMM1.
Transformed weights are specific to their backend and must not be interchanged.

FP8 `x` is E4M3 `[capacity,H]`, with FP32 `x_sf` `[capacity,1]` for channelwise
or `[capacity,H/128]` for blockwise. W4A16 `x` is BF16 `[capacity,H]`, and
`x_sf` is an empty `[capacity,0]` view. `mega_moe_pre_dispatch` fills these
inputs and routes. FP8 also quantizes activated GEMM1 output to E4M3; W4A16
keeps BF16 activated output. All four activations are fused into GEMM1.
These backends write BF16 GEMM2 scatter results and launch a separate combine
kernel inside the complete C++ compute call. Combine handles the generation
barrier, weighted reduction and dispatch-counter recycling.

An optional `cumulative_local_expert_recv_stats` is a contiguous device int32
vector with one element per local physical expert, initialized by the caller.
Compute adds valid routed assignments, including zero-weight assignments;
it does not reset these cumulative statistics. Keep weights, output, workspace
and statistics alive until execution and any captured graph replays finish.

The common compute arguments retain their names and meaning. Precision-specific
entry points omit the MXFP4 `recipe`: FP8 granularities are selected by
the workspace, W4A8 weight groups are fixed at 32, and W4A16 does not quantize
activations. SwiGLU-OAI uses
keyword-only `activation_alpha=None` (effective default `1.702`); an explicit
alpha is accepted only for OAI. SiTU uses `situ_beta=4` and
`situ_linear_beta=25`; `situ_linear_beta=None` disables the up softcap, while
`situ_beta` must be positive and finite. All pre-dispatch paths accept int32
or int64 routing IDs and store int64 IDs in the workspace.
Routed SwiGLU/STEP/SwiGLU-OAI backends round clamp boundaries to BF16. For these
MegaMoE paths, `activation_clamp=None` or `+inf` disables clipping; zero is
an active clamp boundary. STEP clips SiLU(gate), while SwiGLU clips gate
before sigmoid. SiTU rejects any explicit
`activation_clamp`. `fast_math=True` selects native-reciprocal multiplication
for SiTU divisions and post-activation FP8 quantization; `False` uses regular
FP32 division. Both modes always use native PPU sigmoid and tanh. Input
pre-dispatch quantization has no `fast_math` argument and is unchanged.

##### PPU 1.0 INT8 MegaMoE

On 810E, `int8_int8_mega_moe` uses per-token activation scales and
per-channel weight scales. GEMM1 accumulates in INT32 and dequantizes to
FP32 for gated activation. The result is rounded once to BF16 before
per-token INT8 quantization for GEMM2. GEMM2 retains BF16 scatter and
weighted combine.

```python
import deep_gemm

buffer = deep_gemm.get_symm_buffer_for_mega_moe(
    group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
    mma_type="int8xint8")
l1_weights, l2_weights = deep_gemm.transform_weights_for_mega_moe(
    (w13_int8, w13_scales), (w2_int8, w2_scales))

deep_gemm.mega_moe_pre_dispatch(
    hidden_states, topk_ids, topk_weights,
    buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
    num_tokens=hidden_states.shape[0], group_size=0, mma_type="int8xint8")
deep_gemm.int8_int8_mega_moe(output, l1_weights, l2_weights, buffer)
```

Workspace allocation, weight preparation and pre-dispatch share the MXFP4 APIs.
Weight preparation selects the format from the raw weight dtype.
See [MegaMoE APIs](deep_gemm/mega/__init__.py) for parameter details and
[test_mega_moe.py](tests/test_mega_moe.py) for a complete example.

#### MegaHC for Qwen on M890

[`deep_gemm.mega_hc`](docs/api/mega_hc.md) fuses four-branch residual updates,
RMSNorm, mixing and next-gate prediction for BF16 inputs with H=2048 or 2560.
Pack weights once with `pack_mega_hc_weights` for both decode and prefill.

#### HyperConnection (HC) prenorm GEMM

We provide a HyperConnection (HC) prenorm GEMM that fuses the prenorm square-sum reduction into a TF32 GEMM. Call `deep_gemm.tf32_hc_prenorm_gemm` with a BF16 input `a`, a TF32 weight `b`, and it produces the TF32 output `d` together with the per-row square sum `sqr_sum` used by the subsequent normalization. The K-split configuration is selected automatically based on the K dimension.

For more information, please refer to the `tf32_hc_prenorm_gemm` function documentation.

#### Mega-mHC for DeepSeek V4 and V4.1 (810E and M890)

`deep_gemm.mega_mhc` fuses residual update, coefficient prediction, input
mixing, and RMSNorm with `hc_mult=4` into caller-provided output buffers.

- **DeepSeek V4 normal on Zhenwu 810E and M890** (`H=4096` or `7168`): pass `None`
  for both `shifted_prev_mix` and `new_prev_mix`. Input mixing uses the newly
  predicted pre-mix coefficients internally.
- **DeepSeek V4.1 Flash shifted on Zhenwu 810E and M890** (`H=5120`): pass
  both pre-mix tensors. Input mixing uses `shifted_prev_mix`, and
  `new_prev_mix` receives the coefficients for the next call.

Only shifted mode on M890 with `num_sinkhorn_iters=20` accepts a non-`None`
`shared_expert`. Pass a contiguous BF16 tensor of shape `[T, 5120]` on the
same device as `x`, with a 16-byte aligned address and no overlap with any
output. The kernel rounds `x + shared_expert` to BF16 before applying
`post_mix`. Omitting this trailing argument or passing `None` preserves the
original behavior. Output buffers and layouts are unchanged.

810E supports BF16, per-token INT8, or both. For INT8, pass contiguous
`y_int8` (INT8, `[T, H]`, 8-byte aligned) and `y_int8_sf` (FP32, `[T, 1]`).
Each row of the BF16-rounded RMSNorm output uses raw scale `amax / 127` in FP32
(`amax = max(abs(row))`, with no floor—unlike the test helper
`deep_gemm.utils.math.per_token_cast_to_int8`'s `1e-4` floor) and an
independent `127 / amax` multiplier (with exact `2^16` prescaling when
`127 / amax` overflows FP32), rounded ties-to-even to `[-127, 127]`. A zero row
produces zero values and `+0.0` scale; a row containing NaN produces zero values
and NaN scale. Dequantization is `y ≈ y_int8.float() * y_int8_sf`, matching
downstream `int8_gemm_nt` consumers.

On M890, provide at least one of `y_bf16` or `y_fp8`. FP8 quantization uses the
BF16-rounded RMSNorm output and requires one of these scale formats:

- **Grouped UE8M0**: one power-of-two scale per 32 values, with four UE8M0
  scales packed into each INT32 element of a `[T, H / 128]` tensor. Use
  `y_gemm_sf` for aligned column-major scales, or `y_routed_sf` together with
  `y_shared_sf` for contiguous routed scales and padded, interleaved shared
  scales. The latter also requires `shared_sf_block_m > 0`.
- **Per-token FP32 (M890 only)**: one FP32 scale per token in a contiguous `[T, 1]`
  `y_token_sf` tensor. `y_token_sf` is an optional extension to the upstream
  API and cannot be combined with the grouped scale outputs. The scale is
  used for dequantization: `y ≈ y_fp8 * y_token_sf`.

810E uses three kernels for residual update, projection, and coefficients.
Only the projection uses Tensor Cell. In normal mode, input mixing and
RMSNorm run after coefficient prediction in the final kernel.

See the [API definition](csrc/apis/mega_mhc.hpp) for argument and layout requirements,
and [the reference and correctness tests](tests/test_mega_mhc.py) for a
complete invocation.

#### DeepSeek V4.1-Flash QKV LoRA projection (M890)

`deep_gemm.experimental.v41f_qkv_lora` consumes per-token FP8 activations, such
as Mega-mHC's `(y_fp8, y_token_sf)` output, and per-channel FP8 projection
weights. It runs QKV-A and Q-B with Q-A and KV RMSNorm, Q-A quantization, and
KV RoPE. It writes BF16 Q with 32,768 main columns and 4,096 optional indexer
columns into the caller's buffer and updates the byte-addressed SWA cache.
See the [API guide](docs/api/v41f_qkv_lora.md) for tensor layouts, Graph replay,
and upstream differences.

#### DeepSeek V4.1-Flash Wv/O projection (M890)

`deep_gemm.experimental.v41f_wv_o_proj` consumes FP8 MegaAttention context
with per-token, per-group scales and per-channel FP8 projection weights. It
runs grouped Wv, full-row FP8 quantization, and O in one cooperative launch.
It writes BF16 hidden states with 5,120 columns into the caller's buffer.
See the [API guide](docs/api/v41f-wv-o-proj.md) for tensor layouts, Graph replay,
and upstream differences.

#### Einsum (batched GEMM with fused permute)

We provide einsum-style batched GEMM interfaces that fuse a `(1,0,2)` permute on the LHS into the GEMM flow, currently supporting the `bhr,hdr->bhd` expression:

- `deep_gemm.fp8_einsum`: FP8 LHS/RHS with FP32 scales (per-channel or blockwise) and BF16 output.
- `deep_gemm.int8_einsum`: INT8 LHS/RHS with FP32 per-channel scales and BF16 output.

Both take `(tensor, scales)` tuples as `a`/`b`, write to the BF16 output `d`, and optionally accumulate onto `c`.

For more information, please refer to the `fp8_einsum` and `int8_einsum` function documentation.

#### Interfaces exposed but not yet implemented

For API compatibility with the upstream DeepGEMM, some symbols are exported by `deep_gemm` but are **not yet ported to the PPU build**. Calling them raises `NotImplementedError`:

- K-axis grouped GEMMs: `k_grouped_fp8_gemm_nt_contiguous`, `k_grouped_fp8_gemm_tn_contiguous`
- M-grouped NN contiguous: `m_grouped_fp8_gemm_nn_contiguous`
- FP8xFP4 dense GEMMs: `fp8_fp4_gemm_nt`, `fp8_fp4_gemm_nn`, `fp8_fp4_gemm_tn`, `fp8_fp4_gemm_tt`
- FP8xFP4 M-grouped GEMMs: `m_grouped_fp8_fp4_gemm_nt_contiguous`, `m_grouped_fp8_fp4_gemm_nn_contiguous`, `m_grouped_fp8_fp4_gemm_nt_masked`
- `fp8_gemm_nt_skip_head_mid`

Dense FP8 GEMM supports only NT. The `fp8_gemm_{nn,tn,tt}` entry points raise
an error. For dense BF16, see [supported layouts by device](#normal-dense-gemms-non-grouped).

#### Utilities

The library provides some utility functions besides the above kernels:

- `deep_gemm.set_num_sms` / `get_num_sms`: set/get the maximum CU count to use on the current device
  On 810E, BF16 dense Tensor uses `min(num_sms, 20)`; SIMT uses `64 - (20 - num_sms)` for 1–20, and `num_sms` for 21–64.
  `0` restores automatic selection (20 Tensor / 64 SIMT). Counts come from the device; settings above its total CU count are rejected.
- `deep_gemm.set_tc_util` / `get_tc_util`: set/get an approximated tensor cell utilization ratio
- `deep_gemm.set_pdl` / `get_pdl`: enable/disable Programmatic Dependent Launch (PDL)
- `deep_gemm.set_compile_mode` / `get_compile_mode`: set/get the JIT compile mode
- `deep_gemm.set_ignore_compile_dims`: configure dimensions to ignore during JIT compilation
- `deep_gemm.set_block_size_multiple_of`: constrain block sizes to be multiples of a given value
- `deep_gemm.get_mk_alignment_for_contiguous_layout`: get the group-level M/K alignment requirement for grouped contiguous layout
- `deep_gemm.get_tma_aligned_size`: get the required AIU alignment size
- `deep_gemm.get_mn_major_tma_aligned_tensor`: get an MN-major AIU-aligned tensor
- `deep_gemm.get_col_major_tensor`: get a column-major tensor
- `deep_gemm.transform_sf_into_required_layout`: transform scaling factors into the layout required by the target recipe

The library also provides some environment variables, which may be useful:

- **General**
  - `DG_FP8_CHANNELWISE_PROMOTION`: set to `1` before process startup to enable segmented FP32 accumulation for M890P channelwise FP8 Dense GEMM with K > 4096, including TP1 ReduceScatter and the V4.1 Flash first QKV projection. The default (`0`) favors throughput but may lose accuracy under cancellation. Multi-rank AllGather and ReduceScatter retain their existing promotion policy.
  - `DG_JIT_DEBUG`: `0` or `1`, print more JIT debugging information, `0` by default
- **JIT cache related**
  - `DG_JIT_CACHE_DIR`: string, the cache directory to store compiled kernels, `$HOME/.deep_gemm` by default
  - `DG_JIT_DISABLE_SHORTCUT_CACHE`: `0` or `1`, bypass the native PPU1.5 dense BF16 (including FP32 output and GEMV), FP8, INT8 and FP4 compiled-variant lookup and regenerate the JIT source on every call, `0` by default. `DG_JIT_DEBUG=1` also bypasses this lookup. Tensor pointers and launch arguments are always refreshed.
- **HGCC/HGRTC selections**
  - `DG_JIT_USE_HGRTC`: `0` or `1`, use HGRTC instead of HGCC, faster compilation but maybe have lower performance for some cases, `0` by default
  - `DG_JIT_HGCC_COMPILER`: string, specified compiler path; will find in `PPU_SDK` or `PPU_HOME` env by default
- **Compiler options**
  - `DG_JIT_CPP_STANDARD`: integer, native HGCC C++ standard version, `17` by default (replaces `DG_CPP_STANDARD`); HGRTC uses C++17
  - `DG_JIT_DISABLE_PCH`: `0` or `1`, disable precompiled headers during JIT compilation, `0` by default
  - `DG_JIT_PTXAS_VERBOSE`: `0` or `1`, show detailed PTXAS compiler output, `0` by default
  - `DG_JIT_WITH_LINEINFO`: `0` or `1`, embed source line info for profiling tools, `0` by default
  - `DG_JIT_PRINT_LOAD_TIME`: `0` or `1`, print the kernel load time, `0` by default
  - `DG_JIT_DUMP_ASM` / `DG_JIT_DUMP_SASS`: `0` or `1`, save `kernel.sass` after a fresh compilation; cache hits skip export, `0` by default
- **Runtime**
  - `DG_USE_PYTORCH_ACBLASLT_HANDLE`: `0` or `1`, use the PyTorch-managed acBLASLt handle instead of the built-in one, `0` by default
  - `SAIL_DEEPGEMM_LUT_PATH`: directory containing external GEMM tuning tables; unset by default. See [External GEMM tuning tables](#external-gemm-tuning-tables).
- **Testing**
  - `DG_USE_PPU_TOOLS`: `0` or `1`, skip the built-in Kineto profiling to stay compatible with external tools (Asight Systems / Asight Compute / Compute Sanitizer), `0` by default

For additional examples and details, please refer to [the test code](tests/test_core.py) or review the corresponding Python documentation.

#### External GEMM tuning tables

Set `SAIL_DEEPGEMM_LUT_PATH` before the first GEMM call. Tables are loaded
on demand and cached for the process lifetime. Files use the name
`<device_name>_<precision>_<gemm_type>.lut`, where `device_name` is the
runtime device property name, including any spaces. Supported precision
names are `bf16`, `int8`, `fp8_blockwise`, `fp8_channelwise`, and `fp4`;
supported GEMM types are `densegemm`, `groupednopad`, and `groupedmasked`.

Each non-comment row contains positive integers in the following order
(whitespace-separated; `#` starts a comment):

```text
# densegemm: 9 integers
M N K BLOCK_M BLOCK_N BLOCK_K WARP_M WARP_N STAGES
# groupednopad / groupedmasked: 10 integers
NUM_GROUPS M N K BLOCK_M BLOCK_N BLOCK_K WARP_M WARP_N STAGES
```

Dense lookup rounds M up to a multiple of 16 and requires an exact match.
Grouped lookup matches N, K, and group count, then selects the smallest
table M greater than or equal to the requested M. Missing or malformed
files, or queries with no matching entry, fall back to built-in
configuration selection. These tables supply configurations; they do not
run an automatic tuning search. On 810E dense BF16, explicit `configs` override
matching LUT entries; matching entries override automatic dispatch. A parsed
entry that violates the device's tile, alignment or resource requirements is
rejected before JIT/launch, just like an invalid explicit configuration. See the
[LUT loader](csrc/jit_kernels/heuristics/ppu0010/runtime_lut.hpp) for validation rules.

## Optimizations

We indicate the techniques excluded from ACTLIZE with 🐳.

#### Persistent warp-specialization

Following the ACTLIZE design, the kernels in DeepGEMM for PPU adopt warp interleave design, enabling overlapping data movement, MMA instructions, and promotion operations.

#### Common detail optimizations

- Larger block sizes (up to 256x256 🐳)

#### A unified and optimized block scheduler

- [One scheduler](deep_gemm/include/deep_gemm/scheduler.cuh) for all non-grouped and grouped kernels
- [Rasterization](https://github.com/NVIDIA/cutlass/blob/eefa171318b79cbe2e78514d4cce5cd0fe919d0c/media/docs/efficient_gemm.md#threadblock-rasterization) to enhance L2 cache reuse

#### Fully JIT design 🐳

DeepGEMM uses a C++ [Just-In-Time](csrc/jit) (JIT) implementation. Installation builds the C++ extension; kernels are compiled at runtime. This approach offers several advantages:

- GEMM shapes, block sizes, and the number of pipeline stages are treated as compile-time constants
  - Saving registers
  - Compilers may do more optimizations
- Automatic selection of block sizes, number of warpgroups, and optimal pipeline stages
  - But without auto-tuning, the optimal one is deterministically selected
- Full unrolling of the MMA pipelines, providing compilers with more optimization opportunities
  - Very important for small shapes
  - Refer to `launch_k_iterations` in [the kernel file](deep_gemm/include/deep_gemm/fp8_gemm.cuh) for details

Overall, JIT significantly improves performance for small shapes, similar to the approach of the [Triton](https://github.com/triton-lang/triton/) compiler.

#### Unaligned block sizes 🐳

For certain shapes, block sizes aligned to powers of 2 can lead to underutilized SMs. For instance, with `M=256, N=7168`, a typical block size assignment of `BLOCK_M=128, BLOCK_N=128` results in only `(256 / 128) * (7168 / 128) = 112` out of 132 SMs being utilized. To address this, we support unaligned block sizes like 112, enabling `(256 / 128) * (7168 / 112) = 128` SMs to work in such scenarios. Implementing this technique alongside fine-grained scaling requires careful optimization but ultimately delivers performance gains.

## Acknowledgement

DeepGEMM is inspired by the [CUTLASS](https://github.com/nvidia/cutlass) project. Thanks and respect to the developers!

## License

This code repository is released under [the MIT License](LICENSE).

## Citation

```bibtex
@misc{deepgemm2025,
      title={DeepGEMM: clean and efficient FP8 GEMM kernels with fine-grained scaling},
      author={Chenggang Zhao and Liang Zhao and Jiashi Li and Zhean Xu},
      year={2025},
      publisher = {GitHub},
      howpublished = {\url{https://github.com/deepseek-ai/DeepGEMM}},
}
```
