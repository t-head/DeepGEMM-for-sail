# MXFP4 physical-union MQA logits

`deep_gemm.fp4_physical_union_mqa_logits((q, q_scale), kv, weights, blocks, lengths, owners, schedule)` scores one shared union of physical cache blocks per four Verify queries on M890. The caller restores each query's own candidate order and masks positions outside that query's selection.

| Argument | Contract |
| --- | --- |
| `q`, `q_scale` | Contiguous int8 MXFP4 storage `[1024, 1, 32, 64]`; contiguous int32 packed scales `[1024, 1, 32]`. |
| `kv` | uint8 `[pages, 128, 1, 68]` with the existing page-128 MXFP4 layout. Page stride is a multiple of 128 bytes; the last two dimensions retain the packed layout. |
| `weights` | Contiguous BF16 `[1024, 32]`. |
| `blocks` | Contiguous int32 `[256, 8192]` of physical eight-token block IDs; IDs are page-major. |
| `lengths`, `owners` | Contiguous int32 `[1024, 1]` and `[1024]`. Build both with the union: each set of four consecutive rows shares its length and owner, with `owners[r] = r // 4`. Union length is at most 65,536 tokens. |
| `schedule` | Contiguous int32 plan generated from the same lengths and owners. Pass the five-worker plan alone, or on the 39-CU configuration pass the full seven-worker plus five-worker plan, with one sentinel row per plan. The scorer reads only the five-worker plan. Rebuild it after changing either input. |

All operands must be on the same device. The returned BF16 tensor has shape `[1024, 65536]` and follows union order. Scores outside a row's union length are unspecified, including rows with an empty union. This layout extends the existing grouped MXFP4 scorer; its API is unchanged.
