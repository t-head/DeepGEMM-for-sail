# DeepSeek V4.1-Flash Wv/O projection on M890

## Python API

```python
deep_gemm.experimental.v41f_wv_o_proj(x, wv_weight, o_weight, y)
```

The operator consumes FP8 context from MegaAttention and Wv/O projection
weights, runs grouped Wv, full-row FP8 quantization, and O, and writes BF16
hidden states into the caller's `y`. It returns `None` and uses the current
stream on the current M890 device. The
[experimental API registry](../../csrc/apis/experimental.hpp) binds the
C++ entry point `deep_gemm::experimental::v41f_wv_o_proj`.

## Arguments

`M` is the token count from `x` and must be in `[0, 262143]`, subject to
available workspace and tensor memory. Each FP8 argument is a
`(values, scales)` pair. Dequantization multiplies each FP8 value by its
FP32 scale.

| Argument | Values | Scales | Meaning |
| --- | --- | --- | --- |
| `x` | FP8 E4M3FN `[M, 8, 4096]` | FP32 `[M, 8, 1]` | Context covering all eight groups of the local TP=1 projection, with one scale per token and group. |
| `wv_weight` | FP8 E4M3FN `[8, 1024, 4096]` | FP32 `[8, 1024, 1]` | Wv weight with one scale per output channel within each group. |
| `o_weight` | FP8 E4M3FN `[5120, 8192]` | FP32 `[5120, 1]` | O weight with one scale per output channel. |
| `y` | BF16 `[M, 5120]` | | Caller-owned output in hidden-channel order. |

All tensors must be on the current device, contiguous, and 16-byte aligned.
The writable output must not overlap the inputs. Each input row must
represent a valid token. For `M=0`, the function returns after argument
validation without launching a kernel.

### Supported value range

Choose `x`, `wv_weight`, and their scales so that the BF16 Wv projection
produces finite values. The row quantizer clamps the maximum absolute
value to at least `1e-10` before computing the scale. All-zero rows are supported.

Host-side tensor validation covers metadata only. The caller must ensure these
value constraints hold on every execution, including Graph replay after
in-place updates.

## Computation

| Projection | GEMM type | Groups | M | N | K |
| --- | --- | --- | --- | --- | --- |
| Wv | Grouped GEMM | 8 | `M` per group | 1024 | 4096 |
| O | Dense GEMM | 1 | `M` | 5120 | 8192 |

Wv applies the supplied scales and rounds its output to BF16. It flattens
the eight groups in order to form an 8,192-element row for each token and
quantizes that row to E4M3FN. It computes `amax * (1.0f / 448.0f)` for the
FP32 scale and `__fdividef(448.0f, amax)` for quantization, using the
clamped `amax`. A zero row produces zero FP8 codes. O consumes that FP8
pair and its per-channel FP8 weights and writes BF16 hidden states. The
operator has no masking, bias, or collective.

## Upstream compatibility

The [upstream DeepGEMM API at revision `09e7d8e`](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/experimental/v41f_wv_o_proj.hpp)
uses the same argument order, token count, output shape, and caller-owned
BF16 output.

Upstream packs UE8M0 scales for groups of 32 K values into INT32 tensors.
The M890 projection path uses E4M3FN with FP32 scales per context token and
group or weight output channel. This matches SGLang's FP8-channel
MegaAttention and weight loading path. Callers moving from upstream need
to prepare operands in the FP32 scale layout and validate the change in
quantization semantics.

## Caller integration

In SGLang, call the operator after MegaAttention returns the quantized
context and before dispatching either projection. Pass that context pair
and the prepared `mega_wo_a` pair. Their K dimension must follow the
packing order used by the attention backend and SGLang's
`interleave_output_columns`. Pass the logical contiguous N,K O weight.
If the linear layer stores a K,N transpose view, transpose it back during
preparation.

For an output buffer with larger token capacity, pass its contiguous
`y[:M]` slice. Downstream operations can consume the slice directly on the
same stream.

### Stream and Graph replay

Keep inputs and outputs live until work on the stream finishes. For Graph
capture and replay, keep addresses, shapes, and strides fixed. Tensor
values can be updated in place between replays. Concurrent calls use
private intermediates. Coordinate writes to shared output regions.

## M890 implementation

The host selects a plan using `M` and the configured tensor CU count.
Every nonempty input requires cooperative launch and uses one kernel for
the Wv, row quantization, and O phases. Both projections use the same CUTE
tile pipeline for AIU loads, MMA, per-channel scaling, and paired BF16
stores. The prefetch schedule can start the next tile while the current
tile's scales and output are consumed. Compiled occupancy bounds the
cooperative grid.

On 39 configured tensor CUs, both plans use wave-balanced O tiles and
shape-dependent row quantization where applicable. For `385 <= M <= 448`,
the two Wv row tiles publish their progress separately, so each O row tile
can start once its own FP8 rows and scales are ready. The tuned plan
specializes the full tiles at `M=448`.

On 39 CUs the tuned plan keeps Wv results in registers through quantization
for `17 <= M <= 384`. At `M=512` and `M=1024`, Wv processes 256 rows at a
time. Idle CTAs start O on the first half while Wv finishes the second.

For `M=2048` and `M=4096`, Wv finishes row pairs across all eight groups
so idle CTAs can quantize earlier rows. O uses mixed tile widths. Other
`M > 2048` use 256 by 256 tiles with cross-tile prefetch and bounds checks
on partial tiles. For all `M > 2048`, one warp reads an entire BF16 row and
then stores the FP8 codes in its first half. O uses a 16384-byte row stride.
This saves 8192 bytes of workspace per token.

Set `DG_V41F_WV_O_GENERAL=1` to disable additional tuned tile and schedule
overrides. Use the default HGCC JIT on the validated M890 SDK. HGRTC on that
SDK fails to resolve standard headers when compiling the projection.

## Logging and UT replay

Set `show_log=1` to print the selected path, tiles, schedule, and launch
resources. Set `PPU_LIB_SHOW_PARAMS=1` to emit one full-operator
`V41fWvOProj` record per nonempty call. Pass the value after `--format=`
to `tests/run_deep_gemm.py`.

```sh
python tests/run_deep_gemm.py --format \
  'V41fWvOProj,data_type:fp8,quant_type:channel,m:192'
```

UT replay allocates outputs and synthesizes operands from the record. It
checks BF16 output against the split projection reference by default. Pass
`--disable_acc` to run without reference comparisons. The record captures
the data type, quantization type, and M. The replay device selects the plan
using its own configuration. Tensor contents, stream identity, Graph state,
and internal workspace are outside the record's scope.

The [operator tests](../../tests/test_v41f_wv_o_proj.py) cover the general
plan and Graph replay with in-place scale updates.
