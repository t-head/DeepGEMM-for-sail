# Changelog

This document records user-visible changes for formal DeepGEMM-for-sail releases, with the latest release listed first.

DeepGEMM-for-sail maintains its release identifiers independently of the upstream [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) project.

## unreleased

### Fixed

- [M890 masked MXFP4 GEMM](docs/api/masked_fp4.md) keeps scheduler arguments
  alive during dynamic execution and honors explicit static tiles, compatible
  LUT entries and `max_block_n`. Odd N uses WithTsm. Invalid explicit tiles,
  SBO overlap and nonempty signals raise errors before compilation.
- M890P MXFP4 GEMMs and routing require HGCC (`DG_JIT_USE_HGRTC=0`).
  They reject HGRTC before creating JIT files. FP4 four-phase routing
  initializes each padding slot once. Other routing kernels are unchanged.
- MXFP4 checks input scale byte pitches before JIT. GroupedFused uses
  64-bit expert and token offsets, including weights beyond 4 GiB.
  It zero-pads partial K tiles and bounds compact writes. Regenerate FP4
  routing metadata with `moe_align_block_size` to get the flat token vector
  that preserves the exact output row count.
  Mixed-width dynamic builders construct their own epilogue parameters.
  None and empty `out_scale` select BF16 across grouped MXFP4 paths.

### Added

- **M890 BF16 sequence parallelism** adds
  [`bf16_all_gather_gemm_nn`](docs/ALL_GATHER_GEMM.md#bf16-input) for row-parallel
  input gradients and [`bf16_gemm_nn_reduce_scatter`](README.md#bf16-and-fp8-gemm--reducescatter)
  for column-parallel input gradients. Both reuse the packed forward weights
  and the corresponding NT workspace.

- **M890 M-grouped BF16 GEMM** adds `m_grouped_bf16_gemm_nn_contiguous`
  for input gradients using the original forward weights, with optional BF16 accumulation.

- **M890 paged AVG** now supports 16-row KV pages for FP8 (4 heads)
  and MXFP4 (4 or 8 heads). `fp8_paged_mqa_avg_logits` also accepts plain
  E4M3 pages without per-row scales at all supported page sizes. FP8 AVG parallelizes
  paged scheduling metadata generation for small batches.
  See the [AVG indexer](docs/api/indexer.md#avg-indexer).

- **810E Mega-mHC**: supports per-token INT8 output in shifted and normal modes.

- **M890 Mega-mHC**: `mega_mhc` adds an optional `shared_expert=None` argument
  for shifted mode with 20 Sinkhorn iterations. The sum rounds to BF16 before post-mix.

- **M890 dense BF16 GEMM** supports NN, TN and TT with packed inputs,
  BF16 or FP32 output and optional accumulation. All four layouts accept a
  contiguous `[1, N]` row bias through `c` and add it in FP32. 810E remains NT-only.
- [MegaHC](docs/api/mega_hc.md) adds `mega_hc` and `pack_mega_hc_weights`
  for Qwen four-branch BF16 decode and prefill on M890.

- **Standalone activation** now supports `ActivationMode.SILU_OAI` and
  `QuantMode.INT8_CHANNEL` in both `activation_and_mul` and
  `activation_and_mul_masked`. OAI SwiGLU accepts the optional keyword
  `activation_alpha` (default `1.702`). INT8 output includes one FP32 scale
  per token. 810E supports all four activations with BF16 or INT8 output.
  M890 supports all four with all six output modes.
  See [standalone gated activation](README.md#standalone-gated-activation-810e-and-m890).

- On M890P, `experimental.bf16_gemm_nt_with_add_norm` fuses BF16 GEMM, residual addition and RMSNorm.
- On M890P, `experimental.bf16_gemm_nt_with_bias_add_norm` adds a bias before the residual update and RMSNorm.
- On M890P, `experimental.bf16_gemm_nt_with_swiglu` fuses the BF16 gate and up projections with SwiGLU.
- On M890P, `fp8_gemm_nt` supports row bias with FP32 blockwise or channelwise scales.
- On M890P, `experimental.fp8_gemm_nt_segmented_k` (alias `fp8_gemm_nt_segmented_k256`) reads strided 256-element segments with FP32 blockwise or channelwise scales.

### Changed

- **M890 paged FP8 DSA**: H8/H32/H64 share request-grouped scheduling when
  `indices` is supplied. H8/H32 reuse KV loads across query rows; FP32
  epilogue pipelining accelerates long-context H32/H64 tiles. Q blocks expose
  independent KV tasks to preserve parallelism within a request. Metadata remains
  opaque and its capacity depends on the selected tile and CU budget; size
  caller-owned buffers from metadata generated with matching configuration.

- **INT8 MegaMoE** now rounds GEMM2 input codes to the nearest integer
  with ties to even. The previous release truncated toward zero.
  Post-activation quantization also uses a per-row multiplier in place of
  per-element division, which can change FP32 scales and codes near rounding
  boundaries. BF16 activation scratch and input pre-dispatch are unchanged.

### Fixed

- M890P H32 MXFP4 grouped decode with 64-token pages reuses KV across
  consecutive Q blocks. On 39 CUs the schedule now has 235 rows for up to
  four queries and 313 rows for larger inputs. Regenerate
  metadata and recapture graphs after upgrading.

- BF16 AllGather + GEMM selects a compatible K tile for widths such as 320
  and 448. Fused BF16 AllGather and ReduceScatter GEMMs respect lazy negative
  inputs, reject lazy negative outputs and track eager output writes for autograd.

- Dense BF16 GEMM respects lazy negative inputs, rejects lazy negative
  outputs and tracks writes to the output for PyTorch autograd.

## 1.1.0+v1.2.0

### Changed

- **M890 MXFP4 AVG MQA** now returns BF16 only for non-paged and paged H4/H8
  calls. Omit `logits_dtype` when calling
  `fp8_fp4_mqa_avg_logits` or `fp8_fp4_paged_mqa_avg_logits`. The dedicated
  FP8 AVG APIs retain BF16/FP32 output selection through `logits_dtype`.

- **W4A16 grouped GEMM** now requires 8-byte-aligned BF16 output addresses
  for NoPad, Masked, and Fused.

- For **W4A16 VALU on 810E and M890P**, replace a pinned
  `block_m=128, warp_m=64` with `block_m=64, warp_m=64` or use automatic tile
  selection. Regenerate Fused routing metadata when `block_m` changes.

- **Per-token FP8 quantization** in Mega-mHC and the V4.1 Flash projections
  applies a `1e-10` floor to the FP32 row absolute maximum when computing
  scales.

### Added

- **DeepSeek V4.1-Flash projections on M890**

  - **QKV LoRA** adds `experimental.v41f_qkv_lora` for per-token FP8
    activations and per-channel FP8 weights. It runs QKV-A and Q-B with
    Q-A and KV RMSNorm and KV RoPE. It writes BF16 main Q with optional
    indexer Q and updates the caller's SWA cache.
    See the [API guide](docs/api/v41f_qkv_lora.md).
  - **Wv/O** adds `experimental.v41f_wv_o_proj` for FP8 MegaAttention context
    with per-token, per-group scales and per-channel FP8 weights. It runs
    grouped Wv, full-row FP8 quantization, and O in one cooperative launch.
    It writes BF16 hidden states into the caller's buffer.
    See the [API guide](docs/api/v41f-wv-o-proj.md).

- **Mega Gate**: [`bf16_mega_gate`](docs/api/mega_gate.md) supports up to 1,024
  routed experts on Zhenwu 810E and M890 and adds `scoring_func="softmax"`.
  Without bias, softmax runs over the top-k logits. With `bias` or `image_bias`,
  it runs over all experts before adding bias for ranking. Set
  `round_logits_to_bf16=True` to round logits before softmax routing.

- **M890 GEMM + ReduceScatter** adds `bf16_gemm_nt_reduce_scatter` and
  `fp8_gemm_nt_reduce_scatter` for single-host TP1/2/4/8. The FP8 API accepts
  blockwise and per-row/per-channel scales. Both write equal BF16 shards for
  any positive local row count when global M is divisible by TP. Multi-rank
  outputs require a 16-byte-aligned base address. The APIs support reusable
  workspaces and graph replay. See the [calling contract](README.md#bf16-and-fp8-gemm--reducescatter).

- **BF16 x FP32 dense GEMM**: adds `bf16xfp32_gemm_nt` (alias `gemm_bf16xfp32`). Computes
  `D = x @ (w_high + w_low * scale)^T` on the
  BF16 matrix units with FP32 accumulation, where the FP32 weight is supplied
  as two BF16 matrices (typically `scale = 1/256`, i.e. the BF16 high part plus
  a scaled residual). Inputs are BF16 row-major `[m, k]` activations and
  `[n, k]` weights (NT layout); output is BF16 or FP32 row-major `[m, n]`.
  Zhenwu M890P (PPU1.5) uses a fused dual-B cute-free kernel:
  A is streamed once per K partition, high/low products accumulate
  separately in FP32, and the final result is combined and stored once.
  On PPU1.0, two BF16 GEMMs produce FP32 products that are combined before output conversion.
  The public API requires positive even N on both PPU generations.
  The convenience wrapper accepts only `x`, `w_high`, `w_low`, `scale`, and
  `use_fp32_output=False`; GEMM requires no external workspace.

- **Paged sparse MQA**: INT8 and MXFP4 accept KV page strides aligned to
  128 bytes. Their shared metadata builder accepts contiguous `[Q]` or
  `[Q,1]` context lengths and row-padded page tables with column stride 1.

- **Zhenwu810E INT8 AVG MQA**: adds `int8_mqa_avg_logits` and
  `int8_paged_mqa_avg_logits` with H4/H8, logical D128 and BF16 output.
  Accepts explicit FP32 quantization scales per Q/head and per KV token.
  Supports compressed non-paged output and paged `next_n=1..6` with page
  sizes that are positive multiples of 64, using the existing metadata API.
  See the [INT8 AVG API guide](docs/api/indexer.md#int8-on-810e).

- **M890 M-grouped BF16 NT GEMM**: supports optional BF16 C accumulation,
  including in-place `c=d`, and compact expert end offsets through
  `use_psum_layout=True`, including empty experts. Accepts packed MN-major B
  so dgrad can reuse transposed forward weights. Both grouping layouts accept
  different A and D row capacities and leave the ungrouped output tail untouched.

- **M890 K-grouped BF16 wgrad GEMM**: `k_grouped_bf16_gemm_tn_contiguous`
  accepts unequal A/B K capacities, ignoring trailing capacity beyond the
  effective groups, and supports `ks_cpu=None` or `[]` with
  `use_psum_layout=True` to derive group lengths from device end offsets
  without D2H synchronization.
  The separate `k_grouped_bf16_gemm_tn_nopad` entry accepts unpadded BF16
  token rows and device end offsets, removing the per-expert padding and
  repacking step for FP32 weight-gradient accumulation.

- **DeepSeek V4 normal Mega-mHC**: `mega_mhc` supports hidden sizes 4096 and
  7168 on Zhenwu M890 and 810E when both pre-mix arguments are `None`.
  810E supports BF16 output.

- **M890 Mega-mHC MXFP4 output**: pass both `y_fp4` and `y_fp4_sf` to write
  packed MXFP4 with group-32 scales, either on its own or alongside BF16
  and/or FP8.

- **Weighted MQA logits**: M890 FP8 supports native H8 with D64/D128.
  Paged FP8 and INT8 accept optional request IDs in metadata and logits calls.

- **B-swizzled epilogue for grouped GEMM** adds `swizzle_b=True` to
  `m_grouped_fp4_gemm_nt_nopad` and `m_grouped_fp4_gemm_nt_masked`. Prepare
  the weights and scales with
  `preprocess_weights_and_scales(PreprocessMode.MXFP4, False, weight, weight_scale, swizzle_b=True)`
  to enable coalesced 64-bit stores. Requires N divisible by 16 and runs
  without bias or a fused epilogue.

### Fixed

- **Grouped NoPad small-K GEMV** orders each lane's shared-memory reads before
  the next asynchronous refill of the same slot, preventing intermittent
  incorrect results in eager execution and graph replay.
- **W4A16 Fused VALU on 810E and M890P** handles K tails by selecting a
  `block_k` that divides K.
- **M890 K-grouped BF16 wgrad GEMM** uses the paired FP32 store for narrow
  tiles that cannot use four-element stores.
- **Routed MegaMoE** allows up to one hour for Stage 1 dispatch and Stage 2
  combine barriers at a 2 GHz device clock, accommodating staggered rank
  startup.
- **PPU SDK 2.3 builds** use an updated ACTLIZE dependency that accommodates
  the renamed driver header.

### Performance

- **810E dense BF16 GEMM** tunes persistent dispatch, pipeline stages, and
  tile width for regressed shapes. An eligible NoTSM epilogue writes BF16
  or FP32 output directly from registers to global memory.
- **M890 dense BF16 GEMM** expands buffered writeback coverage and fuses
  addition of a separate or in-place C buffer into eligible kernels, with
  C prefetch and FP32 accumulation before output conversion.
- **M890 M-grouped BF16 GEMM** coalesces writeback for staged C accumulation.
- **M890 K-grouped BF16 wgrad GEMM** tunes tile selection and pipeline depth
  for grouped K lengths and adds vectorized FP32 stores and accumulator
  prefetching.
- **Routed MegaMoE** batches cross-rank metadata transfers on 810E and M890P
  and reuses bulk scatter and reduction across both platforms.
  On 810E, automatic 1 KiB scatter pacing starts at 2,048 local tokens by
  default. Set `DG_MEGAMOE_SCATTER_WAIT_THRESHOLD` to change the threshold.
  An explicit `DG_MEGAMOE_SCATTER_WAIT` takes precedence.
- **M890 W4A8 MegaMoE** fuses GEMM2 scatter with weighted top-k combine and
  tunes GEMM tiling and data movement for decode and prefill.
- **M890 MXFP4 DSA and sparse MQA** tune H32/H64 prefill and grouped paged
  decode through KV load reuse, balanced KV splits, and BF16 head reduction.
  Sparse prefill and decode also improve KV loading and H32 reduction.
- **M890 Mega-mHC** tunes shifted decode and prefill, including the
  large-token prefill path. Normal-mode prefill can select its optimized
  ring path above 32,768 tokens.
- **M890 V4.1 Flash projections** tune QKV LoRA tile selection and improve
  Wv/O work balancing, FP8 row quantization, and O-weight prefetch.
- **W4 BF16 epilogues** use four-element stores in W4A16 VALU on 810E and
  M890P, and in eligible W4A16 and W4A8 MMA tiles on M890P. W4A16 VALU and
  MMA also use a distributed split-K reduction.

## 1.1.0+v1.1.0

### Fixed

- **Device properties and CU budgets**: cache architecture and `set_num_sms`
  overrides per current device, so switching devices does not reuse the first
  device's architecture or scheduling budget.
- **Sparse MQA input contracts**: enforce 16-byte input base-address alignment
  consistently for MXFP4 and INT8, in both paged and non-paged compute APIs.

### Added

- **MegaMoE workspace reuse**: allows FP8 channelwise/blockwise, W4A8 and
  W4A16 layers of the same precision to share a symmetric allocation across
  shapes through `SymmBuffer(base=...)`, including eager execution and
  CUDA Graph replay.

- **MegaMoE activation parity**: all MMA types support `swiglu`, `swiglu_step`,
  `swiglu_oai` and `situ` through shared FP32 activation formulas. Native PPU
  sigmoid/tanh are unconditional; `fast_math` selects only the division path.

- **M890 paged MXFP4 DSA request scheduling**: uses consecutive request
  `indices` to reuse KV data across fixed MTP and ragged query rows. Supports
  H32/H64, logical D128, page32/64/128 and BF16 weights/output with public
  `next_n=1`. Context masks remain per query, and metadata generation can be
  captured for replay with changing contexts, request groups and page tables.
  Callers provide the maximum context in each request run's last query.
  Metadata generated without indices retains independent per-query scheduling.

- **M890 NVFP4 W4A8 GEMMs**: adds `gemm_fp8_nvfp4_bf16_nt` and grouped
  nopad, masked and fused-routing variants for FP8 activations and NVFP4
  weights with BF16 output. Callers select fused decoding or per-call
  decode-to-FP8 execution with a reusable workspace. Supports native K16
  E4M3 scales, FP32 global scales, and per-channel or 128x128 outer scales.
  See the [NVFP4 W4A8 API guide](docs/api/nvfp4_w4a8.md).

- **810E Mega-mHC**: adds BF16 support for DeepSeek V4.1 Flash on
  Zhenwu 810E through the existing `mega_mhc` API.

- **Mega-mHC FP8 output**: `mega_mhc` can write FP8 E4M3 alongside or instead
  of BF16. Supports grouped UE8M0 scales and per-token FP32 scales through
  the optional `y_token_sf` API extension.
- **M890 W4FA8 dense NT GEMM**: implements `fp8_fp4_gemm_nt` and its
  `gemm_fp8_fp4_bf16_nt` alias with two-dimensional packed weights and
  scale preprocessing, BF16 output, and optional scalar `inv_scale`.
- **M890 K-grouped BF16 wgrad GEMM**: implements `k_grouped_bf16_gemm_tn_contiguous`
  on PPU1.5 (ZW-M890P), replacing the `NotImplementedError` placeholder. Computes
  `d[g] = c[g] + a_g^T @ b_g` over contiguous K segments with BF16 inputs
  (`a [sumK, M]`, `b [sumK, N]`) and an FP32 `[G, M, N]` accumulator, with in-place
  `c = d` beta=1 accumulation for consecutive micro-batches (a separate `c` is
  copied into `d` first). Group lengths are supplied as a host-side `ks_cpu` list
  mirrored by an int32 `grouped_layout` tensor on device; empty groups (`K_g = 0`)
  keep the existing output, and zero total K returns without computation. Requires
  each group's K to be a non-negative multiple of 128 with zeroed padding,
  contiguous tensors, `use_psum_layout=False`, no custom epilogue, and
  `compiled_dims="mn"`. Registers the upstream-compatible `epilogue.Epilogue`
  interface type, which has no PPU implementations yet.

- **FP8, W4A8 and W4A16 MegaMoE**: adds complete FP8 channelwise/blockwise,
  E4M3 x MXFP4 and BF16 x MXFP4 routed pipelines through the common `SymmBuffer`
  entry and precision-specific weight transforms in `deep_gemm.mega`. Supports
  SwiGLU, STEP, SwiGLU-OAI and SiTU on every backend, separate replica banks
  and reusable library-owned communication state.

- **Mega Gate**: adds `bf16_mega_gate`, fusing BF16 routing GEMM, bias-aware
  Top-k selection, weight normalization and scaling, and optional
  logical-to-physical expert mapping on Zhenwu 810E and 890P.
  Supports `scoring_func="sqrtsoftplus"` (default) and `scoring_func="sigmoid"`.

### Changed

- **MegaMoE activation precision**: all backends consume FP32 GEMM1
  accumulators and use FP32 activation with native PPU sigmoid/tanh.
  Separate row quantizers consume BF16 activation scratch; fused FP4 and
  blockwise FP8 quantization retain FP32 until the final conversion.
  `fast_math` selects fast reciprocal versus regular FP32 division for SiTU
  and post-activation FP8 quantization, independently of native sigmoid/tanh.

- **MegaMoE MMA names**: uses `mma_type="fp4xfp4"`, `"fp8xfp4"`,
  `"bf16xfp4"` and `"fp8xfp8"` consistently across workspace allocation,
  pre-dispatch and precision-specific compute entries. W4A4 also accepts
  `"mxfp4xmxfp4"` as an alias of `"fp4xfp4"`.

- **BF16 dense GEMM**: `bf16_gemm_nt` now supports odd N with BF16 or
  FP32 output on 890P, including an optimized N=1 path. On 810E, N must be
  even except for N=1 without an explicit configuration; that path requires
  K divisible by 8 and 16-byte-aligned inputs. On 890P, the retired
  CUTLASS 3 dense fallback has been removed.

- **M890 W4A4 MegaMoE**: optimizes dispatch, GEMM scheduling, and
  scatter/reduce to improve computation and communication overlap.
  - Renames `activation="step"` to `"swiglu_step"`.
  - Adds `activation="swiglu_oai"` with optional `activation_alpha`
    (default: `1.702`). Allows `situ_linear_beta=None` to disable SiTU
    up softcap.
  - Updates the preprocessed weight layout. Regenerate transformed weights
    from raw weights using `transform_weights_for_mega_moe()`.
  - Requires `mega_moe_pre_dispatch()` to prepare inputs; `x_sf` is now
    internal staging storage and must not be populated using the old layout.
  - Adds `staging_config` to the native C++ interfaces. `SymmBuffer` manages
    and forwards it automatically; public Python callers need no additional
    argument.
  - Extends the supported top-k range from 1–16 to 1–32.
- **810E paged indexer**: rejects page32 in metadata generation and compute
  until the actlize TSM cross-cube addressing issue is resolved. Use page64
  or page128; M890 retains page32 support.

- **Indexer API contracts**: separates legacy FP8/INT8 from MXFP4 weighted
  entry points and removes BF16 Q/K APIs. Legacy FP8 fixes weights/logits to
  FP32; INT8 infers BF16 or FP32 logits from weights dtype and no longer
  accepts `logits_dtype`. New weighted MXFP4 APIs fix weights/logits to BF16,
  omit `clean_logits` / `logits_dtype`, and require compressed non-paged
  output. Weighted paged APIs require `next_n=1`; legacy FP8/INT8 reject
  non-None request indices, while MXFP4 requires them.
- **AVG indexer API**: removes `clean_logits`, makes non-paged
  `max_seqlen_k` mandatory and positive, and defaults all AVG logits to BF16
  with optional FP32 output. Paged AVG retains `next_n=1–6` and places
  `logits_dtype` after `indices`. `fp8_fp4_paged_mqa_avg_logits` accepts only
  MXFP4; ordinary FP8 uses `fp8_paged_mqa_avg_logits`.
- **Paged indexer metadata dtype**: changes `metadata_extra` to
  `(next_n, num_heads, logical_head_dim, qk_dtype)`. `torch.int8` denotes
  MXFP4 on M890 and INT8 on 810E; M890 rejects true INT8 indexer APIs.
  MXFP4 callers now pass logical D128 instead of packed D64.
- **Indexer shape contracts**: rejects unsupported dimensions and head counts
  before dispatch. FP8/INT8 require logical D64/D128; MXFP4 requires D128.
  DSA requires H32/H64, AVG H4, and sparse H32. Adds D64 check-in coverage.
- **Indexer metadata and output layout**: provides a compatibility
  `get_mqa_logits_metadata` stub returning None; dense MXFP4 ignores
  `schedule_meta`. Sparse logits expose only logical candidate columns,
  retaining aligned physical row strides. Legacy `clean_logits` defaults
  to False and rejects True; invalid output positions remain unspecified.
  See the [indexer API guide](docs/api/indexer.md) for complete signatures,
  migration requirements, paged `metadata_extra` settings and recommended
  810E INT8/BF16 and M890 MXFP4/BF16 integration.

- **M890 W4FA8 execution**: expands native tile coverage, unifies automatic
  tile selection, and overlaps streamed weight decoding with FP8 GEMM for
  NoPad/Fused. Adds tile and resource diagnostics through `show_log=1`.
  Streamed execution also admits dense and one-to-seven-expert workloads when
  row count and tile parallelism are sufficient, with native fallback for small
  shapes. Single-part plans allocate one decoded-weight buffer. Existing grouped
  APIs and the nine-element config format remain unchanged.

### Fixed

- **Paged indexer metadata synchronization**: moves the existing scan barriers
  after shared-memory writes in both the main and tail prefix scans, preventing
  incorrect scheduling boundaries without adding barriers. The scheduler stops
  at the exact metadata endpoint. This fixes a race that could cause missing or
  incorrect logits, or continued task execution past the intended endpoint.

- **FP4 fused epilogue shared-memory reuse**: adds a CTA barrier for the
  `SiluAndMulPostQuantFp4` and `SiluAndMulStepPostQuantFp4` path because of
  shared-memory reuse between the mainloop and the epilogue. The activation
  tile must be fully read before the next tile loads A/B into the same storage.
  Applies to both the persistent and the dynamic-tile FP4 kernels; default
  epilogues, tile selection and dispatch are unchanged.

- **W4A16 TSM epilogue shared-memory reuse**: `epilogue_with_tsm` synchronizes
  the K0 warps after copying `sC` to registers whenever another `step_m`
  follows, because the next step reuses the same `sC` storage. The final step
  needs no extra round: the CTA-wide barrier after the epilogue already covers
  it. Tile selection and dispatch are unchanged.

## 1.1.0+v1.0.0

### Added

- **W4A4 MegaMoE**: adds the complete MXFP4 routed MoE pipeline with BF16
  output on PPU1.5, validated on ZW-M890P. Exports workspace allocation,
  weight transformation, input preparation and `fp4_fp4_mega_moe` through
  `deep_gemm.mega` and the package root. Supports SwiGLU, Step, SiTU and
  separate UltraEP replica weight banks; original routing weights are applied
  once in combine. Reusable workspaces manage communication and scratch state,
  including empty ranks and graph replay. Includes correctness tests and optional
  DeepEP benchmarks.
  See the [calling contract](README.md#mega-moe) and
  [test guide](tests/README.MD#routed-moe-correctness-and-performance-tests).
- **Mega-mHC for DeepSeek V4.1 Flash**: adds `mega_mhc` for fused shifted
  mHC computation on Zhenwu M890P, with `hc_mult=4`, hidden size
  `5120`, and BF16 output. Writes the updated residual, mix coefficients,
  and RMSNorm output into caller-provided buffers; FP8 output is not supported.
- **MXFP4 sparse MQA**: adds `get_sparse_mqa_logits_metadata`,
  `fp8_fp4_sparse_mqa_logits`, `get_paged_sparse_mqa_logits_metadata`, and
  `fp8_fp4_paged_sparse_mqa_logits` for sparse prefill and paged decode on
  Zhenwu M890P. Supports 32 heads, head dimension 128, and sparse KV blocks of
  8 or 16 tokens. Returns BF16 logits compacted by selected block slot;
  paged Q uses `[T,1,32,64]` packed codes and `[T,1,32]` scales.
- **External GEMM tuning tables**: adds `SAIL_DEEPGEMM_LUT_PATH` for dense,
  grouped nopad, and grouped masked GEMMs, with device/precision-specific
  files and fallback to built-in configuration selection.
- **STEP FP4 epilogues**: adds `activation_type="silu_and_mul_step"` to
  FP4 grouped nopad, masked, and fused activation/quantization epilogues
  enabled by `out_scale`. This mode clamps the gate result after SiLU.
- **M890 W4A8 MoE GEMMs**: adds `m_grouped_gemm_fp8_fp4_bf16_nt_nopad`,
  `m_grouped_gemm_fp8_fp4_bf16_nt_masked`, and `m_grouped_gemm_fp8_fp4_bf16_nt_fused` for per-row
  E4M3 activations and group-32 MXFP4 weights. Uses FP4 MMA dequantization
  to E5M2, E4M3 x E5M2 MMA, FP32 accumulation, and BF16 output.
- **W4A8 scheduling and scale handling**: provides independent automatic
  tile/resource selection, fused gather with grouped unpadded output, and
  masked valid-row execution. Requires `N%64=0` and `K%128=0`.
  `W4A8_MXFP4_MMA` preprocessing returns a third scalar `weight_inv_scale`,
  applies a shared power-of-two exponent shift into `[114,140]`, and rejects
  exponent codes 0 and 255 or exponent ranges spanning more than 26. The
  inverse is applied to activation row scales exactly once per GEMM.
- **A8W4 INT8 MoE GEMMs**: adds `m_grouped_gemm_int8_int4_bf16_nt_masked`
  and `m_grouped_gemm_int8_int4_bf16_nt_nopad` for INT8 per-token activations and
  portable packed signed-INT4 per-channel weights on Zhenwu 610 / 610E / 810 / 810E
  (PPU001). Converts INT4 to INT8 in-register for INT8 x INT8 MMA with INT32
  accumulation and BF16 output. Requires `K%32=0` and `N%8=0`; checkpoint weights
  need `preprocess_a8w4_weight` for the device-specific permutation.
- **M890 standalone activation**: adds
  `activation_and_mul(activation_mode, quant_mode, input, ...)` and
  `activation_and_mul_masked(activation_mode, quant_mode, input, masked_m, ...)`.
  Required `ActivationMode` selects `SILU`, `SITU`, or `SILU_STEP`; required
  `QuantMode` selects `BF16`, `FP8_CHANNEL`, `FP8_BLOCK`, `MXFP4`, or `MXFP8`.
  BF16 returns a tensor; quantized modes return values and scales.
  Dense `route_ids` skips negative rows on device, including graph replay;
  skipped values/scales are unspecified. Masked `expected_m` is a scheduling
  hint and never limits valid-row coverage. `SILU_STEP` clamps after SiLU.
  Replaces the `silu_and_mul` / `situ_and_mul` and `ActivationQuantMode` bindings.
- **Activation quantization and execution**: supports FP32 per-row or
  group-128 FP8 scales, natural MXFP8 scales, and natural or reordered
  M-major MXFP4 scales. FP8-channel can fold a GEMM weight inverse into its
  returned row scales. Processes eight consecutive elements per
  thread with native packed conversions, vector stores, and a shared
  MXFP4/MXFP8 double-buffered pipeline. Partial tiles and unaligned input
  are supported.
  Clamp boundaries round to BF16; other intermediate arithmetic uses
  FP32 with native PPU sigmoid. SiTU supports configurable gate/up softcaps.

### Changed

- **Package versioning**: combines DeepGEMM's own version, its release version,
  and the PPU SDK version, e.g. `1.1.0+v1.0.0.ppu2.2.0`.
- **Paged MQA page sizes**: extends regular paged MQA from page size 64
  to 32, 64, and 128.
- **Canonical GEMM bindings**: promotes existing short GEMM names to the
  C++ bindings, while retaining the corresponding old long names as
  Python top-level aliases. Callers importing old names directly from
  `deep_gemm.deep_gemm_cpp` must migrate to the short names or top-level
  `deep_gemm` imports.
- **Scale-layout helper**: moves `transform_sf_into_required_layout` from
  Python utils to a C++ binding. Import it from `deep_gemm`; the old
  `deep_gemm.utils` definition has been removed.
- **Unified weight preprocessing**: introduces
  `preprocess_weights_and_scales(mode, fuse_activation, weight, weight_scale)`
  and exports `PreprocessMode`. Both `mode` and `fuse_activation` are explicit
  arguments; the function returns the processed weights and scales (plus
  `weight_inv_scale` for `W4A8_MXFP4_MMA`). With `fuse_activation=False`,
  `MXFP4` and `W4A8_MXFP4_MMA` also accept omitted or `None` weights and
  return `None` in the weight slot. Scales remain required; W4A8 derives
  dimensions and alignment from `[E,N,K/32]` scales.
- **W4 preprocessing layouts**: accepts naturally packed weights and group-32
  scales for `W4A16_INT4`, `W4A16_MXFP4`, `W4A16_MXFP4_MMA`, and
  `W4A8_MXFP4_MMA` with `fuse_activation=False`. Applies the corresponding
  weight/scale rearrangements; MMA modes retain the natural packed weight layout.
  The W4A8 preprocessing mode rearranges the adjusted E8M0 scales in `[114, 140]`.
- **MXFP4 preprocessing**: `PreprocessMode.MXFP4` with
  `fuse_activation=False` preserves packed weights and converts E8M0 scales
  to padded uint16 M/N-major layout. With `fuse_activation=True`, gate/up
  weights and scales are interleaved before the same scale conversion.
  `preprocess_mxfp4_scales` remains as a deprecated scale-only alias, and
  `preprocess_mxfp4_weight_for_act_and_quant_fusing` remains as a deprecated
  activation-fusion alias. Unsupported mode/fusion combinations report an error.

### Removed

- **W4A16 MXFP4 with BF16 scales**: removes `fp4_use_bf16_scale` from
  `m_grouped_gemm_w4a16_nopad`, `m_grouped_gemm_w4a16_masked`, and
  `m_grouped_gemm_w4a16_fused`, together with the MXFP4-with-BF16-scale
  path. Explicitly passing the old keyword, even as `False`, is no longer
  accepted. Old MXFP4-with-BF16-scale data must be converted to a supported
  format and preprocessed with the matching W4A16 mode; deleting the
  keyword alone does not migrate that data. INT4 weights with BF16 scales
  remain supported.

### Fixed

- Defaults `fp8_paged_mqa_logits` to `clean_logits=False`, matching the
  existing requirement to mask out-of-context positions externally.
  `clean_logits=True` remains unsupported for paged MQA.
- Fixes compilation with PyTorch 2.13.
- Fixes the dynamic INT8 GEMM architecture selection on Zhenwu 810E and
  calculates INT8 shared-memory requirements from the final tile configuration.

## [1.1.0+v0.1.0](https://github.com/t-head/DeepGEMM-for-sail/tree/v1.1.0_v0.1.0_release) — Initial Public Release

This is the first formal public release of DeepGEMM for PPU. The version identifier follows the repository's current release naming convention.

### Platform Support

- Supports Zhenwu 610 / 610E / 810 / 810E / M890 platforms.

### Kernels and Operators

- Provides BF16, INT8, and FP8 dense NT GEMMs, plus grouped NT GEMMs in contiguous, masked, and no-pad layouts.
- Provides MXFP4 dense, grouped masked, and grouped no-pad NT GEMMs.
- Provides W4A16 grouped masked, no-pad, and fused MoE kernels, using MXFP4 weights on M890 and INT4 weights on Zhenwu 610 / 610E / 810 / 810E.
- Provides implicit-permute fused MoE GEMMs for BF16, INT8, FP8, MXFP4, and W4A16 workloads, with `moe_align_block_size` generating routing and scheduling metadata.
- Adds optional fused `silu_and_mul` plus MXFP4 post-quantization epilogues for FP4 MoE GEMM1 paths.
- Provides non-paged and paged MQA-logits operators for BF16, INT8, FP8, and FP4 inputs.
- Provides TF32 HyperConnection prenorm GEMM with fused per-row square-sum reduction.
- Provides FP8 and INT8 einsum-style batched GEMMs with fused LHS permutation for `bhr,hdr->bhd`.

### JIT and Runtime

- Integrates the PPU toolchain with offline HGCC compilation and optional HGRTC runtime compilation.
- Provides C++ and Python-template JIT paths with runtime specialization for shapes, layouts, tile configurations, pipeline stages, and precision modes.
- Adds persistent kernel caching, in-process runtime caching, compile-only warm-up support, and configurable compiler diagnostics.
- Launches JIT-compiled kernels on the caller's current PyTorch stream.

### Performance and Scheduling

- Uses persistent warp-interleaved execution to overlap data movement, MMA instructions, and promotion operations.
- Provides unified rasterized block scheduling, unaligned tile sizes, and block tiles up to `256x256` for improved L2 reuse and wave utilization.
- Adds adaptive tile selection and prologue-overlap scheduling for BF16 DenseGEMM on M890.
- Adds deterministic fused MoE routing for both small and large routed-token workloads.

### Build and Validation

- Provides `develop.sh` for in-tree development builds and `install.sh` for wheel-based installation.
- Packages the JIT headers, ACTLIZE dependencies, and shipped tuning configurations with the Python package.
- Provides format- and caselist-driven correctness and profiling tools for dense, grouped, fused MoE, and attention workloads.
