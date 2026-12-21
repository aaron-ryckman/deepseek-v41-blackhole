# SPDX-License-Identifier: Apache-2.0
"""Device lookahead for the idle prefetch. Off unless the router switch is on.

After layer L's pre-gate residual is on the device, the decode trace scores
layer L+k's gate and writes six expert ids into a persistent buffer. The host
reads that buffer once, at the same place it reads route ids, and enqueues the
ids that are not already resident.

The scoring math matches the served router: FP32 ``x @ W.T``, ``sqrt(softplus)``,
add the checkpoint bias, stable top-6 (lower expert id on a tie). On the device
the gate weight is already stored transposed and padded, so the op is the same
matmul the layer's own router runs. The bias is the checkpoint bias (``_true_bias``
when zero-stall recorded it), not the residency-adjusted bias: a residency bias
would name experts that are already in.

CPU tests cover the math, the id parse, and the enqueue. The matmul itself runs
only when the switch is on, inside the captured trace, and is checked on a card.
"""

from __future__ import annotations

from .fidelity import COUNTERS, router_prefetch_enabled
from .fid_layer_read import (
    LayerBatch,
    bf16_words_to_array,
    flat_words,
    read_together,
    router_rows_from_words,
    split_side_wait,
)
from .fid_prefetch import fresh_router_ids, note_router_read, prefetch_lead

# Unread slots stay at this id. It is inside the padded gate and outside 0..383,
# so a host parse drops it and a real expert 0 is not mistaken for empty.
_EMPTY = 511
_LOGGED = False


def score_gate(row, weight, bias, top_k=6):
    """Served gate on the host. ``weight`` is ``[experts, hidden]`` (checkpoint layout).

    Returns the top expert ids, best first. Ties keep the lower id.
    """
    import torch

    row = torch.as_tensor(row, dtype=torch.float32).reshape(-1)
    weight = torch.as_tensor(weight, dtype=torch.float32)
    bias = torch.as_tensor(bias, dtype=torch.float32).reshape(-1)
    if weight.ndim != 2 or weight.shape[1] != row.numel() or bias.numel() != weight.shape[0]:
        raise ValueError("gate shape differs")
    count = int(top_k)
    if not 1 <= count <= weight.shape[0]:
        raise ValueError("top_k differs")
    scores = torch.nn.functional.softplus(row @ weight.T).sqrt() + bias
    order = torch.argsort(scores, descending=True, stable=True)
    return [int(expert) for expert in order[:count].tolist()]


def parse_id_rows(rows, lead, n_layers):
    """Map each source row to the layer it predicts.

    ``rows[source]`` is the top-6 written while layer ``source`` ran. Those ids
    belong to layer ``source + lead``. A row of empty sentinels is skipped.
    Returns ``(predictions, valid_ids)`` with predictions ``[(target, ids), ...]``.
    """
    step = int(lead)
    limit = int(n_layers)
    found = []
    valid = 0
    for source, row in enumerate(rows):
        target = source + step
        if target < 0 or target >= limit:
            continue
        ids = fresh_router_ids(row, ())
        if not ids:
            continue
        valid += len(ids)
        found.append((target, ids))
    return found, valid


def _log_install(lead):
    global _LOGGED
    if _LOGGED:
        return
    _LOGGED = True
    print('{"event": "fid_prefetch_router", "lead": %d}' % int(lead), flush=True)


class RouterAhead:
    """Per-layer id slots, filled on device during the decode trace."""

    def __init__(self, n_layers, rows, lead):
        self.n_layers = int(n_layers)
        self.rows = int(rows)
        self.lead = int(lead)
        self.views = None
        self.picks = None
        self.batch = LayerBatch(self.n_layers, 6, fill=_EMPTY)

    def attach(self, plan):
        """Allocate one sentinel row per layer. The trace overwrites scored rows.

        Called once, before capture, and only when the switch is on. Each
        sentinel is its own tensor so a concat does not alias one buffer.
        """
        import torch
        import ttnn

        if self.n_layers < 1 or self.rows < 1:
            raise ValueError("router-ahead needs layers and rows")
        self.views = plan.views
        blank = torch.full((self.rows, 1, 1, 6), _EMPTY, dtype=torch.int32)
        self.picks = [
            plan.upload(blank.clone(), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)
            for _ in range(self.n_layers)
        ]

    def score(self, layer, x):
        """Score layer ``L+k`` from this layer's residual. Device ops only.

        No host read. Layers with no target keep their sentinel. The ids are
        copied into this layer's slot, which was allocated before capture, so
        an earlier segment's trace and the last segment's concat share one
        buffer. The host maps the slot to the target at read time.
        """
        import ttnn

        target = layer + self.lead
        if self.picks is None or self.views is None or target < 0 or target >= self.n_layers:
            return
        router = self.views[target].router
        bias = getattr(router, "_true_bias", None)
        if bias is None:
            bias = router.bias
        logits = ttnn.matmul(
            x,
            router.weight,
            dtype=ttnn.float32,
            compute_kernel_config=router.compute_config,
        )
        scores = ttnn.sqrt(ttnn.softplus(logits, beta=1.0, threshold=20.0))
        _values, indices = ttnn.topk(ttnn.add(scores, bias), 6, dim=-1)
        picks = ttnn.reshape(
            ttnn.to_layout(ttnn.typecast(indices, ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT),
            (self.rows, 1, 1, 6),
        )
        ttnn.copy(picks, self.picks[layer])

    def keep_ids(self, plan):
        """Fold every layer's ids into one buffer the token-end read copies."""
        import ttnn

        if not self.picks or any(piece is None for piece in self.picks):
            raise RuntimeError("router-ahead ids were not allocated")
        plan.keep("router_ids", ttnn.concat(list(self.picks), dim=0))

    def bind_reader(self, plan):
        """One read of row 0's six ids per source layer. Speculative rows stay on device."""
        n_layers, rows = self.n_layers, self.rows

        def reader():
            tensor = plan.store.get("router_ids")
            if tensor is None:
                return None
            raw = plan.read(tensor).reshape(n_layers, rows, 6)[:, 0, :]
            COUNTERS.add(fid_side_reads=1)
            return raw

        self.batch.bind(reader)


def install_router_ahead(plan):
    """Attach the device scorer, or leave the plan without one.

    Prefill plans and an off switch return None and allocate nothing. The lead
    is fixed here, because the trace records which layers run the extra gate.
    """
    plan._router_ahead = None
    if getattr(plan, "prefill", False) or not router_prefetch_enabled():
        return None
    views = getattr(plan, "views", None)
    if not views:
        return None
    ahead = RouterAhead(len(views), plan.rows, prefetch_lead())
    ahead.attach(plan)
    plan._router_ahead = ahead
    _log_install(ahead.lead)
    return ahead


def _volume(tensor):
    volume = 1
    for dim in tensor.shape:
        volume *= int(dim)
    return int(volume)


def pack_fid_side(plan):
    """Pack the hidden projection and the router ids into one uint16 buffer.

    No device op unless both buffers are already on the plan. Bfloat16 and
    uint16 are the same width, so the projection is bitcast (the bits stay,
    the values are not converted) and untilized. Tile padding is dropped
    there, and the host span is that logical word count. The trace this runs
    in is the one ``finish_live`` already syncs.
    """
    store = getattr(plan, "store", None) or {}
    if "hidden_proj" not in store or "router_ids" not in store:
        return False
    import ttnn

    hidden_u16 = ttnn.to_layout(
        ttnn.bitcast(store["hidden_proj"], ttnn.uint16),
        ttnn.ROW_MAJOR_LAYOUT,
    )
    hidden_words = _volume(hidden_u16)
    router_words = _volume(store["router_ids"])
    packed = ttnn.concat(
        [
            ttnn.reshape(hidden_u16, (1, 1, 1, hidden_words)),
            ttnn.reshape(store["router_ids"], (1, 1, 1, router_words)),
        ],
        dim=-1,
    )
    plan.keep("fid_side", packed)
    plan._fid_side_words = (hidden_words, router_words)
    return True


def read_packed_side(plan):
    """Read the packed side buffer once and hand each channel its rows.

    The single wait is split by payload words into the two existing timers.
    Both words are two bytes, so this is the byte share. The shares add up
    to the wait. ``fid_side_reads`` goes up by one.
    """
    from time import perf_counter

    store = getattr(plan, "store", None) or {}
    if "fid_side" not in store:
        raise RuntimeError("side channels were not packed")
    span = getattr(plan, "_fid_side_words", None)
    ahead = getattr(plan, "_router_ahead", None)
    if span is None or ahead is None:
        raise RuntimeError("side channel span is missing")
    hidden_words, router_words = int(span[0]), int(span[1])
    layers = int(ahead.n_layers)
    rows = int(ahead.rows)
    if hidden_words != layers * 128 or router_words != layers * rows * 6:
        raise ValueError("fid side span differs")
    started = perf_counter()
    raw = plan.read(store["fid_side"])
    elapsed = (perf_counter() - started) * 1000.0
    COUNTERS.add(fid_side_reads=1)
    words = flat_words(raw)
    if len(words) < hidden_words + router_words:
        raise ValueError("fid side buffer is short")
    hidden = bf16_words_to_array(words[:hidden_words], layers, 128)
    plan._raw_hidden = hidden
    hidden_ms, router_ms = split_side_wait(elapsed, hidden_words, router_words)
    if hidden_ms:
        COUNTERS.add(evict_hidden_readback_ms=hidden_ms)
    batch = getattr(plan, "_fid_hidden_batch", None)
    if batch is not None:
        for index, row in enumerate(hidden.tolist()):
            batch.stash(index, row)
    id_rows = router_rows_from_words(
        words[hidden_words : hidden_words + router_words], layers, rows, 6
    )
    predictions, valid = parse_id_rows(id_rows, ahead.lead, layers)
    note_router_read(valid, router_ms)
    offer = getattr(getattr(plan, "pager", None), "offer_router", None)
    if offer is not None and predictions:
        offer(predictions)
    return predictions


def read_fid_layers(plan):
    """Read this token's small per-layer batches and enqueue router ids.

    Router ids, when the switch built them, are the first batch. Anything else
    in ``plan._fid_layer_batches`` is read in the same timed section. The
    hidden projection is not read here when it was packed into ``fid_side``:
    ``read_packed_side`` is the one-copy path for that pair. On this path the
    router wait counter is the wall time of the whole section.
    """
    ahead = getattr(plan, "_router_ahead", None)
    extra = [item for item in (getattr(plan, "_fid_layer_batches", None) or []) if item is not None]
    store = getattr(plan, "store", None) or {}
    router_ready = ahead is not None and "router_ids" in store
    if not router_ready and not extra:
        return []
    batches = []
    if router_ready:
        ahead.bind_reader(plan)
        batches.append(ahead.batch)
    batches.extend(extra)
    results, elapsed = read_together(batches)
    if not router_ready:
        return []
    predictions, valid = parse_id_rows(results[0], ahead.lead, ahead.n_layers)
    note_router_read(valid, elapsed)
    offer = getattr(getattr(plan, "pager", None), "offer_router", None)
    if offer is not None and predictions:
        offer(predictions)
    return predictions
