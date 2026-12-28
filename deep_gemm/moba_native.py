"""Reusable workspace compatibility API for DeepGEMM paged MoBA logits."""

from functools import lru_cache

import torch

from . import _C


def load_native():
    return _C._run_paged_mqa_moba_logits


def probe_verify4_scan_order(rows, max_context_len, device):
    """Validate DeepSelect on whole 512-column tiles and warm the default order."""
    if not 0 < rows <= 65532 or rows % 4 or not 0 < max_context_len <= 196608:
        raise ValueError("expected complete quartets and context capacity in [1, 196608]")
    with torch.cuda.device(device):
        return _verify4_scan_order(rows, (max_context_len + 2047) // 2048, torch.cuda.current_device()).clone()


# Captured graphs retain raw pointers to these small permutations. Keep
# them alive and never expose mutable cached storage to callers.
@lru_cache(maxsize=None)
def _verify4_scan_order(rows, tiles, device):
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm up Verify4 before graph capture or supply scan_order")
        try:
            import deep_select
        except ImportError as exc:
            raise RuntimeError("install DeepSelect or pass an explicit Verify4 scan_order") from exc

        width = tiles * 512
        # Place winners in every tile. Also check a constant row, a partial
        # tie and a truncated row, since unsorted order is wheel-dependent.
        cols = torch.arange(width, device="cpu")
        scores = torch.zeros((4, width), dtype=torch.float32, device="cpu")
        scores[0, torch.linspace(0, width - 1, 511, device="cpu").long()] = torch.arange(1, 512, dtype=torch.float32, device="cpu")
        scores[2] = cols % 17
        scores[3] = torch.where(cols < max(511, width - 313), cols % 8, -torch.inf)
        probe = scores.to(device).repeat(rows // 4, 1)
        selected = deep_select.topk(probe, 511, sorted=False, return_value=False, indices_type=torch.int32)[1].cpu()
        order = torch.unique_consecutive(selected[0] // 512)
        if not torch.equal(order.sort().values, torch.arange(width // 512, device="cpu")):
            raise RuntimeError("DeepSelect did not scan complete 512-column tiles")
        ids = (order[:, None] * 512 + torch.arange(512, device="cpu")).flatten()
        chosen = scores[:, ids].argsort(descending=True, stable=True)[:, :511]
        expected = ids[chosen.sort().values].repeat(rows // 4, 1)
        if not torch.equal(selected, expected):
            raise RuntimeError("DeepSelect scan or cutoff ties differ from Verify4 order")
        return order.to(device=device, dtype=torch.int32)


# Stable IDs shared with mqa_moba_logits_types.cuh.
_INDEXERS = {
    "bf16": 0,
    "fp8": 1,
    "fp8_k32": 2,
    "fp8_single": 3,
    "fp8_single_fp32": 4,
    "fp8_fused": 5,
    "fp8_pipeline": 6,
    "fp8_vector_pipe_row": 23,
}


class DynamicMobaRouter:
    """Stable Top511 for a fixed capacity and changing device-side requests.

    Use max_query_len=1 for decode or 4 for verify. A larger capacity
    supports mixed batches including prefill. All metadata are contiguous
    int32 device vectors. Update contents in place between graph replays.

    The output order is decreasing signed score then increasing logical
    block ID. Unused query rows and result slots contain -1. This plan
    reuses its outputs and scratch on a single caller stream.
    """

    def __init__(self, max_rows, max_requests, max_context, device, *, max_query_len=None,
                 tile=None, num_slots=None, history=None):
        device = torch.device(device)
        if max_query_len is None:
            max_query_len = min(max_rows, max_context)
        self._plan = _C._DynamicMobaPlan(max_rows, max_requests, max_context, max_query_len, tile or 0, device)
        self.blocks = self._plan.blocks
        self.positions = self._plan.positions
        self.workspace_bytes = self._plan.workspace_bytes
        if num_slots is None:
            num_slots = max_requests if history is None else history.size(0)
        if not 0 < num_slots < (1 << 22):
            raise ValueError("invalid number of MoBA slots")
        if history is None:
            history = torch.full((num_slots, 512), -1, device=device, dtype=torch.int32)
        elif (history.device != self.blocks.device or history.dtype != torch.int32 or
              not history.is_contiguous() or history.shape != (num_slots, 512)):
            raise ValueError("invalid MoBA anchor history")
        self.history = history

    def __call__(self, q, cache, pages, cu_seqlens_q, start_positions, *,
                 request_indices=None, anchor_rows=None, reuse=None):
        """Route the active prefix of q or reuse a previously saved ranking.

        Request b owns rows [cu_seqlens_q[b], cu_seqlens_q[b+1]) with
        positions starting at start_positions[b]. Repeated offsets denote
        empty requests. request_indices[b] selects a page-table and history
        slot (defaults to b). Active slots must be distinct when saving.
        anchor_rows[b] names a flattened query to save, or -1. A nonzero
        reuse[b] truncates the saved prefix and appends newer complete
        blocks. A save, missing anchor, or rollback triggers fresh scoring.
        Rolling back before an anchor invalidates it until a new save.
        """
        return self._plan.run(q, cache, pages, cu_seqlens_q, start_positions,
                              request_indices, anchor_rows, reuse, self.history)

    def reuse_anchors(self, cu_seqlens_q, start_positions, *, request_indices=None):
        """Reuse only. No cache reads or scoring. Missing or rolled-back
        anchors yield -1 positions and IDs. Use __call__ for fresh fallback.
        """
        return self._plan.reuse_anchors(cu_seqlens_q, start_positions, request_indices, self.history)

    def reset(self, slots=None):
        """Invalidate history before reassigning slots to new requests."""
        if slots is None:
            self.history.fill_(-1)
        else:
            self.history.index_fill_(0, slots.long(), -1)


class RaggedMobaRouter:
    """Reusable MoBA TopK for a fixed ragged query batch.

    cu_seqlens_q and start_positions are host integer sequences. Request b
    owns q[cu_seqlens_q[b]:cu_seqlens_q[b+1]], starting at the given token
    position. Its end must be <= 10 * 2**20. Empty requests are skipped.
    pages is an int32 device tensor [batch, max_pages], with one physical
    page per 64 tokens. Prefix pages can be shared between requests.

    Returns int32 blocks [rows, 511] and positions [rows]. IDs are relative to
    each request, and unused slots in the 511 columns are -1. Output and
    scratch storage are reused. Long prefill may use an internal stream
    that rejoins the caller before returning. Reuse a plan on a single
    caller stream. The shape metadata must stay fixed during
    graph replay. workspace_bytes excludes outputs and caller-owned inputs.

    refine_topk=True re-evaluates compact cutoff candidates with K32
    FP32 products in fixed single-slab prefill (up to 1M tokens). It
    keeps the compressed score grid and cannot recover a key rejected
    in a different bin. Decode keeps its usual selection.
    The option does not change the workspace size.

    fused_decode=True enables a bounded-memory path for batches with equal
    lengths, q=1..8 and start >= 2048, up to 1M total tokens per request.
    Use 16-byte aligned cache pages. Short and intermediate rows can
    reuse output or candidate storage for packed bins and refine the cutoff
    from the original keys. For Q1 with up to eight requests, 2049 to
    4096 eligible keys use two bins per byte. These bins are temporary
    and do not change the cache format or the returned block IDs.
    Longer rows retain filtered candidates and merge
    with a device-side check and a streaming fallback. On eligible batches
    packed bins, GEMV and the multi-query warp pipeline require the cache
    base and page stride to be multiples of 128 bytes. Other 16-byte
    aligned layouts use the grouped kernels automatically. Set fused_decode
    to "resident" to require single-CTA selection up to 32K. Unsupported
    shapes with True keep the original path. Inspect fused_queries (zero
    for the original path), resident and candidate_capacity on the plan.
    resident indicates no separate candidate buffer.
    decode_stats is None for the original path, otherwise a reused int32
    device view with columns (admitted count, ordered bound bits, fallback).
    The count is zero for packed bins and can exceed capacity on overflow.
    Fallback codes are 0 for regular selection, 1 for a streaming rescan
    and 2 for candidate radix. Fused output IDs are a set. Their order
    can change across kernel specializations.
    """

    def __init__(self, cu_seqlens_q, start_positions, device, *, tile=None, refine_topk=False, fused_decode=False):
        self.refine_topk = refine_topk
        if fused_decode not in (True, False, "resident"):
            raise ValueError('expected fused_decode=True, False or "resident"')
        mode = 2 if fused_decode == "resident" else int(fused_decode)
        self._plan = _C._RaggedMobaPlan(cu_seqlens_q, start_positions, torch.device(device), tile or 0, mode)
        self.fused_queries = self._plan.fused_queries
        self.resident = self._plan.resident
        self.candidate_capacity = self._plan.candidate_capacity
        self.decode_stats = self._plan.decode_stats
        self.blocks = self._plan.blocks
        self.positions = self._plan.positions
        self.workspace_bytes = self._plan.workspace_bytes

    def __call__(self, q, cache, pages):
        return self._plan.run(q, cache, pages, self.refine_topk)


class MobaRouter:
    """Reusable Q8K4 routing workspace for one request on one stream.

    Pass transformed BF16 queries [rows,32,256], uint8 MXFP4 cache
    [pages,16,136] and a valid int32 logical-to-physical page map.
    Returns up to 511 complete 4-token blocks per query, padded with -1,
    and query positions. Results are overwritten on the next call.
    Ordering and tie-breaking are unspecified.

    Up to four queries share a direct paged decode path. It uses half2
    products on normalized operands and accumulates scaled results in FP32.
    Choose "fp8_vector_pipe_row" for compact prefill. FP4 projection and
    single-MMA FP8 dots feed a compressed signed-score selector. Ambiguous
    cutoffs are resolved at full single-MMA precision. sort_keys is opaque.
    For dense FP32 logits use "fp8_pipeline" as the single-MMA reference.
    "fp8_single", "fp8_single_fp32" and "fp8_fused" expose the basic,
    explicit accumulation and fused selection paths respectively.
    "fp8" and "fp8_k32" use residual compensation, the latter always
    applying K32 scales explicitly. All FP8 modes may differ from BF16.

    Above 2**20 tokens choose "fp8_vector_pipe_row" with fuse=True.
    This path merges local Top511 lists and supports stage=0 only.
    It never retains a context-wide score matrix.

    stage=0 runs both phases. For diagnostics set retain=True and call
    stage=1 (prepare and score), then stage=2 (select) on the same inputs.
    After a row schedule failure, stage=2 also recomputes scores to avoid
    interpreting retained keys in the wrong layout.
    """

    def __init__(self, rows, start, device, *, tile=None, retain=False, fuse=True, indexer="bf16"):
        if rows < 1 or start < 0 or start + rows > 10 * (1 << 20):
            raise ValueError("invalid query span")
        if indexer not in _INDEXERS:
            raise ValueError(f"indexer must be one of {tuple(_INDEXERS)}")
        self.indexer = _INDEXERS[indexer]
        compact = rows > 4 and indexer == "fp8_vector_pipe_row"
        if compact and not fuse:
            raise ValueError("compact routing requires fuse=True")
        if tile is not None and (tile < 64 or tile > 4096 or tile % 64):
            raise ValueError("tile must be a multiple of 64 in [64,4096]")
        self.start, self.rows, self.fuse = start, rows, fuse
        self._ragged = None
        if start + rows > (1 << 20):
            if indexer != "fp8_vector_pipe_row" or not fuse or retain:
                raise ValueError("long routing requires fp8_vector_pipe_row, fuse=True and retain=False")
            self._ragged = RaggedMobaRouter([0, rows], [start], device, tile=tile)
            self.blocks, self.positions = self._ragged.blocks, self._ragged.positions
            self.tile = tile or 1024
            self.workspace_bytes = self._ragged.workspace_bytes
            self.sort_keys = self.scores = None
            return
        self.tile, self.width, self.windowed, self.work = _C._get_paged_mqa_moba_logits_workspace(
            rows, start, tile or 0, self.indexer, retain, torch.device(device)
        )
        self.pipelined = self.windowed
        self.op = load_native()
        self.positions, self.blocks = self.work[:2]
        self.workspace_bytes = sum(t.nbytes for t in self.work[2:])
        self.sort_keys = self.work[4] if compact else None
        self.scores = None if compact else self.work[4]

    def __call__(self, q, cache, pages, stage=0):
        if len(q) != self.rows:
            raise ValueError("workspace row count mismatch")
        if self._ragged is not None:
            if stage != 0:
                raise ValueError("sharded routing requires stage=0")
            return self._ragged(q, cache, pages.unsqueeze(0))
        self.op(q, cache, pages, self.work, self.start, self.tile, stage, self.fuse, self.indexer)
        return self.blocks, self.positions
