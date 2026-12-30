# Split MXFP4 MegaMoE

Use the [W4A4 setup](../../README.md) to prepare transformed weights, an EP
workspace and an output tensor. The default phase (0) runs a full forward.

On M890P, replace the complete forward with the following sequence
**after one pre-dispatch**. Every EP rank must use the same phase order and
keep its arguments, weights, routing data, output and workspace alive and
unchanged between launches. Run on the same host thread and device.

```python
deep_gemm.mega_moe_pre_dispatch(
    hidden_states, topk_ids, topk_weights,
    buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
    num_tokens=hidden_states.shape[0], group_size=32, mma_type="fp4xfp4")
try:
    for phase, l2_sms in ((7, 0), (8, 24), (4, 0)):
        deep_gemm.set_mega_moe_phase_config(phase, l2_sms)
        deep_gemm.fp4_fp4_mega_moe(output, l1_weights, l2_weights, buffer)
finally:
    deep_gemm.set_mega_moe_phase_config()  # restore thread-local full mode
```

L1 (7) and reduction (4) use the device SM count, ignoring `set_num_sms()`.
Scatter and synchronization (8) require `1 <= l2_sms <= device SM count`.
This scales the occupancy-based CTA grid; it does not reserve physical CUs.
Order pre-dispatch → 7 → 8 → 4 on one stream, or use explicit event waits
across streams. Read the output or reuse the workspace only after reduction
completes. For Graph capture, warm up first, capture the entire ordered
sequence and retain the same buffers and addresses through replay.

Resetting the phase does **not** reset workspace generation or readiness tags.
If interrupted, finish the sequence on all ranks or stop outstanding work
and recreate the workspace collectively before reuse.

## Multi-rank validation

The automatic check-in runner can have just one PPU. To cover the split
API and the low-expert-count paths, install the candidate wheel and run
these checks from a directory containing its `tests/` but no source
`deep_gemm/` package. Use two free M890P devices for the first command
and eight for the rest.

```bash
export show_log=1
torchrun --standalone --nproc-per-node=2 -m pytest -q -s -x \
  -k smoke_split_phases tests/test_mega_moe.py
for case in flash_verify_7_local flash_draft_3_local; do
  torchrun --standalone --nproc-per-node=8 tests/test_mega_moe.py \
    --case "$case" --ep 8 --routing random --reference-tokens 0
  torchrun --standalone --nproc-per-node=8 tests/test_mega_moe.py \
    --case "$case" --ep 8 --routing skewed --reference-tokens 0 \
    --tokens 1 128 --edge-cases
done
```

The EP2 test compares split and complete forwards, checks phase reset and
invalid budgets, and exercises an empty rank. The two EP8 cases check the
complete forward against the quantization-aware reference. The second run
also changes routes and weights on Graph replay. Seven and three local
experts model the local shapes only, not 64-rank communication.

In the L2 launch logs, check the selected tile **and** shared memory:
a pipeline with two slots uses BM64 and one with four slots uses BM128.
The regular path can also select a tile with the same BM. A shape alone
is not proof that the overlap path ran.
