# Masked MXFP4 GEMM on M890

`m_grouped_fp4_gemm_nt_masked` and its alias
`m_grouped_gemm_fp4_fp4_bf16_nt_masked` share the PPU interface from
DeepGEMM-for-sail revision `a80f571580144bc3b04af9e7198a52fcb77fbc65`.
This fork uses packed bytes, paired scales and PPU-specific launch options.
The signature and return type are unchanged. Neither PPU FP4 kernel implements
the SBO signal protocol. Leave `enable_sbo_overlap` false and omit `signal`
or supply an empty tensor. Requests for overlap or nonempty signals now fail
before preprocessing, including a standalone nonempty `signal` with overlap off.

MXFP4 GEMM and its routing require M890P (PPU0015) and HGCC
(`DG_JIT_USE_HGRTC=0`, the default). Set this before the first JIT call,
including non-FP4 operators. The process keeps its first compiler instance.
If HGRTC was initialized, start a new process with HGCC selected. Switching
the environment to zero in that process cannot replace the compiler.
SDK 2.2.1 HGRTC lacks standard
headers required by the MXFP4 include chain. Dense, masked, NoPad,
GroupedFused and FP4 routing reject HGRTC before JIT or cache writes.

## Inputs and outputs

- For G experts and logical reduction length K, pass contiguous uint8 A
  [G, capacity, K/2] and B [G, N, K/2], each paired with its MXFP4 scales.
  The low nibble comes first. Each 32 logical values share one E8M0 scale.
  Keep both operands, their scales, mask, outputs and any nonempty bias on the current
  accelerator. Dimensions, logical K and the hint must fit positive signed
  32-bit integers. Outputs must be disjoint from one another and all inputs.
  For strided input scales the overlap check includes gaps between rows.
- Dense, masked, NoPad and GroupedFused MXFP4 require physical **m, n <= INT_MAX / 2**
  (1,073,741,823). The transposed AIU descriptor doubles the uint16 pitch in
  signed int, so both 2 × m and 2 × n must fit before JIT. Use row capacity
  for masked m, total rows for NoPad, and check both token and routed row
  counts for GroupedFused. Even N can reach 1,073,741,822, subject to the
  separate tile and output restrictions below.
- For each scale tensor use `rows = capacity` for A and `rows = N` for B.
  With packed byte width `P = K/2`, raw uint8 scales have shape
  `[G, rows, ceil(P/16)]`. For an odd byte count the masked API also accepts
  a final padding byte. Raw byte offsets must be even. The MXFP4 preprocessor pairs bytes into uint16
  `[G, rows, ceil(P/32)]`, or one pair per 64 logical values. The native
  strides are `(rows * ceil(P/32), 1, rows)`, ignoring singleton dimensions.
  The API checks the input shape before conversion and the paired layout
  afterward. A matching row stride alone does not establish capacity.
- Dense uses the same scale widths with shapes `[M, width]` and `[N, width]`.
  NoPad uses `[M, width]` for A and `[G, N, width]` for B. Both check the
  exact raw or paired extent and the operand device before preprocessing.
  A singleton width is valid only when the corresponding K extent fits.
- `masked_m` is a contiguous int32 count vector of length G. Each count must
  lie in [0, capacity]. Only the corresponding leading rows per expert are
  written, in input order. Empty experts write nothing. `expected_m` is a
  positive scheduling hint independent of capacity and actual device counts.
- Supply contiguous BF16 output [G, capacity, N] for A times transposed B,
  with optional contiguous FP32 expert bias [G, N]. Empty bias means no bias.
  For dense, masked and NoPad BF16 outputs, even N requires a 4-byte
  aligned output pointer because NoTsm stores pairs. Odd N uses scalar
  WithTsm stores and requires 2-byte alignment. Contiguous offset views
  must meet these requirements at the first element of the view.
  With `swizzle_b=True`, preprocess B with matching swizzle, use N divisible
  by 16 and 8-byte aligned output, and omit bias and fusion.
- Omitted, `None` and empty `out_scale` select BF16 and leave an empty tensor
  unchanged. Only a nonempty `out_scale` requests fusion. This also applies
  to GroupedNoPad and GroupedFused.
- For fused activation and MXFP4 output, interleave gate/up weights as
  described in the [README](../../README.md). N must be divisible by 64.
  Omit bias. Supply uint8 output [G, capacity, N/4] and uint16 `out_scale`
  [G, capacity, ceil(N/128)]. The call changes the latter's row stride to
  one in place. The existing activation and clamp modes are unchanged.
- Callers own the buffers. Keep them alive on the selected device and stream
  through completion. Graph replay may update data and counts in place while
  preserving captured addresses and shapes. Static calls return
  `(block_m, ceil(N/block_n))`. Dynamic calls retain the legacy
  `(128, ceil(N/128))` tuple. Actual tiles vary by expert.

## Selection before compilation

An explicit `configs=(sms, bm, bn, bk, wm, wn, stages, smem)` selects a
static tile. The host recomputes shared memory and requires
`1 <= sms <= deep_gemm.get_num_sms()`. The same tile checks apply to runtime
table entries, which use the configured CU count.

- BM and BN are at most 256. BM is a multiple of 16 starting at 16 and BN
  is a multiple of 32 starting at 32. Above 64, either dimension must be
  a multiple of 64 so its uint16 scale panel spans whole 128-byte units.
- Packed BK is 64 bytes or a multiple of 128 bytes up to 512. Use 2–8 stages.
- WM and WN must each be a multiple of 16 from 16 to 64 and divide BM and BN
  respectively. Both warp counts must be powers of two, except that the
  48-row recipe allows three 16-row warps. The block uses
  `32 * (BM / WM) * (BN / WN)` threads, at most 1024. For bias or odd N,
  the WithTsm copy must tile a `(16 * BM / WM) × BN` panel exactly with
  `min(threads, BN)` lanes per copy row.
- Fusion requires **BN = 64 or a multiple of 128**. At BN = 64 adjacent
  blocks write separate bytes of a scale pair. Wider blocks must advance by
  whole pairs. BN = 192 would overlap a neighboring block's scale slot.
- For fusion let W = (BM / WM) × (BN / WN), R = physical row capacity
  (total output rows for NoPad or GroupedFused), and S = ceil(N / 128).
  Before JIT the host checks **W × (N / 4) ≤ 2,147,483,647** bytes and
  **R × max(S, ceil(BN / 128)) ≤ 2,147,483,647** uint16 slots in 64 bits.
  The first bounds the signed warp advance and the smaller initial lane
  offset. The second covers both the SFD layout and its tile stride, even
  for a partial tile. A stored scale index within a group is at most R×S−1.
  Group bases and D row strides use 64-bit offsets, including BF16 NoTsm
  and WithTsm. Neither the hint nor the live counts reduce these bounds.
  At 16 warps N = 536,870,848 fits the byte bound and 536,870,912 fails.
  At four warps the latter fits for up to 511 rows. Incompatible LUT hits
  and unsafe dynamic families fall through to the next selection step.
- The checked 64-bit shared-memory size includes scale padding and epilogue
  storage. It must be positive and at most 262,144 bytes. Masked fusion
  requires the activation buffer to fit inside the mainloop allocation.
  GroupedFused places scales after the larger of A+B and the activation tile.
  With (BM, BN, BK, WM, WN, stages) = (128, 256, 64, 64, 64, 2), it uses
  70,976 bytes. Masked fusion rejects the same tile because the 67,584-byte
  activation exceeds the 52,544-byte mainloop allocation.
- The power-of-two `max_block_n` (default 256, minimum 32 or 64 with fusion)
  bounds every path. Invalid explicit tiles and missing legal static fallbacks
  raise an error before JIT.

Without an explicit tile, a compatible external [table](../../README.md#external-gemm-tuning-tables)
entry wins. Masked lookups use G, expected M, N and logical K. Incompatible
hits are ignored. The selector then tries dynamic tiling followed by the
built-in static heuristic. **Built-in grouped static selection requires
N >= 32** for Masked, NoPad and GroupedFused, including BF16 output.
This lower bound applies only to the built-in fallback. Explicit tiles,
eligible LUT hits and DynamicTile retain their own checks. Fused activation
and quantization still require N divisible by 64.

Set `DG_USE_MOE_DYNAMIC_TILE=1` to opt into the existing DynamicTile
families. The default is off. Dynamic execution requires even N, no bias
and enough width for every builder in the selected family. SmallEM needs
128 columns and the other families need 256. Use `show_log=1` to inspect
the selected family or static epilogue.

The dynamic JIT key includes the shape specialization, family, entry point,
epilogue, clamp mode, B swizzle and launch constants checked by the kernel.
Capacity, grid size, pointers and per-expert counts remain runtime inputs.

## Shared kernel addressing

GroupedFused takes contiguous K-major uint16 A scales and N-major uint16
B scales [G, N, ceil(K/64)]. Pass matching metadata from
`moe_align_block_size`. Expert e starts at **e × N × (K/2)** packed bytes
and **e × N × ceil(K/64)** uint16 scale elements. These products and token
offsets use 64-bit arithmetic. Each tensor byte extent must fit signed
64 bits. The host also bounds the fused scheduler's block count by INT_MAX.
At N = K = 8192 expert 128 starts at byte 4,294,967,296.

### GroupedFused routing and partial tiles

Use contiguous int32 `topk_ids[tokens, topk]` with positive dimensions.
Use a 16-byte aligned A pointer and a 4-byte aligned BF16 destination.
Keep outputs disjoint from each other, inputs and routing metadata.
Allocate exactly `R = tokens * topk` rows for BF16 D [R, N] or packed
D [R, N/4] and SFD [R, ceil(N/128)], including slots for dropped routes.
The single-block aligner supports up to 1024 experts through 16384 routes,
the larger path up to 1023. Pass all four routing tensors unchanged.
For FP4 the returned `sorted_token_ids` is now a flat vector of length
`R + G * (BM - 1)`, reserving each expert's maximum padding. Only complete
blocks have four-int metadata records. The previous rounded matrix lost R
and must be regenerated. The host checks the exact extent without reading
device counts. The kernel checks metadata bounds and clips BF16, packed
and scale writes to the remaining physical rows.

Dropped routes (expert IDs outside `[0, G)`) have `inv_perm == -1`.
Filter them before gathering. For example, restore a zero-filled tensor
in token and top-k slot order, retaining the mask to distinguish drops.

```python
valid = inv_perm >= 0
restored = D.new_zeros(D.shape)
restored[valid] = D.index_select(0, inv_perm[valid].long())
restored = restored.view(*topk_ids.shape, D.size(1))
valid = valid.view_as(topk_ids)
```

For graph replay, keep buffers at fixed addresses. Boolean indexing has
data-dependent size, so perform this example after replay. To capture
restoration too, gather with `inv_perm.clamp_min(0).long()` and zero
dropped slots with a fixed-shape `torch.where`. Capture routing and GEMM
together. Update `topk_ids` in place before each replay so the graph rebuilds the
metadata for the new assignments.

The seven-entry config starts with the CU count. The tile follows the
geometry rules above, with an even number of warps from 2 to 32 and
packed BK in {64, 128, 256, 512}. Each warp handles at most four 16-row
and four 16-column fragments. BK/32 must exceed one and divide 32 for
paired-warp scale copies. A single warp and BK=384 fail before routing
or GEMM compilation. GroupedFused uses explicit `configs` or
built-in heuristics. It does not consult runtime LUT files.
Packed K need only be a positive multiple of 16 bytes. On a partial tile
A uses 16-byte zero-fill copies guarded by token and column, SFA checks
the paired K extent, and AIU zero-pads B and SFB at the actual tensor bounds.

DynamicTile keeps the scheduler arguments alive throughout the launch.
Each builder constructs its own epilogue parameters from the launch fields.
For example, LargeK at N = 384 can use both aligned BN = 128 and unaligned
BN = 256 within one launch, including swizzled or fused output paths.
