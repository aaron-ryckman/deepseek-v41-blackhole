# SPDX-License-Identifier: Apache-2.0
"""Selection for a row pass: row 0's picks for every row, or one top-k per row.

Decode and prompt passes each have a mode. Both default to shared. A prompt plan
reads ``prefill_mode``; nothing else changes what shared captures.
"""

import os

import torch

MODES = ("shared", "per-row")
INDEX_TOPK = 512


def _select_mode(value, primary, forwarded):
    """Explicit value, else ``primary`` or ``forwarded``, else shared.

    An explicit mode, including ``shared``, takes precedence over the environment.
    """
    if value is None or value == "":
        value = os.environ.get(primary) or os.environ.get(forwarded) or ""
    if not isinstance(value, str):
        raise ValueError("row select must be shared or per-row")
    value = value.strip()
    if value == "":
        return "shared"
    if value not in MODES:
        raise ValueError("row select must be shared or per-row")
    return value


def row_select_mode(value=None):
    """Explicit value, else DS41_ROW_SELECT or QWEN38_DS41_ROW_SELECT, else shared."""
    return _select_mode(value, "DS41_ROW_SELECT", "QWEN38_DS41_ROW_SELECT")


def prefill_select_mode(value=None):
    """Explicit value, else DS41_PREFILL_SELECT or QWEN38_DS41_PREFILL_SELECT, else shared."""
    return _select_mode(value, "DS41_PREFILL_SELECT", "QWEN38_DS41_PREFILL_SELECT")


def selection_mode(prefill, decode_mode, prefill_mode="shared"):
    """Which selection a plan captures. Prompt plans read ``prefill_mode``."""
    if decode_mode not in MODES or prefill_mode not in MODES:
        raise ValueError("row select must be shared or per-row")
    return prefill_mode if prefill else decode_mode


def row_lengths(position, rows, ratio):
    """Compressed entries row r may score: index < (position + 1 + r) // ratio."""
    if type(position) is not int or position < 0 or type(rows) is not int or rows < 1:
        raise ValueError("row lengths need a position and at least one row")
    if type(ratio) is not int or ratio < 1:
        raise ValueError("compress ratio must be a positive integer")
    return tuple((position + 1 + row) // ratio for row in range(rows))


def blocks_hidden(position, row, ratio):
    """Compressed blocks the pass-start cut hides from ``row``.

    Shared scores through ``(position + 1) // ratio``. Row ``row`` may score
    through ``(position + 1 + row) // ratio``.
    """
    if type(row) is not int or row < 0:
        raise ValueError("row is a non-negative integer")
    shared = row_lengths(position, 1, ratio)[0]
    own = row_lengths(position, row + 1, ratio)[row]
    return own - shared


def slab_slot(row, pick, k=INDEX_TOPK):
    """Column of row ``row``'s pick ``pick`` inside an R*k slab."""
    if row < 0 or pick < 0 or pick >= k or k < 1:
        raise ValueError("slab slot is outside this row's segment")
    return row * k + pick


def slab_segment_mask(rows, k=INDEX_TOPK):
    """Additive [rows, rows*k] mask. Row r is open only on columns [r*k, (r+1)*k)."""
    if type(rows) is not int or rows < 1 or type(k) is not int or k < 1:
        raise ValueError("segment mask needs a positive row count and width")
    mask = torch.full((rows, rows * k), -float("inf"))
    for row in range(rows):
        mask[row, row * k : (row + 1) * k] = 0.0
    return mask


def _bf16_ulps(left, right):
    """Distance between two nonnegative values after a bfloat16 round."""
    pair = torch.tensor([float(left), float(right)], dtype=torch.bfloat16).view(torch.int16).to(torch.int32)
    return abs(int(pair[0]) - int(pair[1]))


def selection_overlap(card_ids, scores, k):
    """Compare one row's on-card ids with a host top-k of ``scores``.

    Scores are rounded to bfloat16, which is the type the card ranks. A pick that is
    not in one particular host top-k still matches when its rounded score is at least
    the k-th: that is a tie at the cut. ``overlap`` is the size of the intersection
    with one stable host top-k (higher score, then the lower index).
    """
    ids = torch.as_tensor(card_ids, dtype=torch.int64).reshape(-1)
    rounded = scores.detach().float().reshape(-1).to(torch.bfloat16).float()
    if type(k) is not int or k < 1 or ids.numel() != k:
        raise ValueError("overlap compares one top-k of ids")
    finite = torch.isfinite(rounded)
    usable = int(finite.sum())
    result = dict(overlap=0, matched=0, k=k, unique=len(set(ids.tolist())), misses=[], kth=None, worst_ulps=None, ok=False)
    if usable == 0:
        result["misses"] = [int(index) for index in ids.tolist()]
        return result
    take = min(k, usable)
    kth = torch.topk(rounded, take).values.min()
    result["kth"] = float(kth)
    order = torch.argsort(rounded, descending=True, stable=True)
    host = set(order[:take].tolist())
    card = [int(index) for index in ids.tolist()]
    result["overlap"] = len(set(card) & host)
    misses = []
    worst = None
    for index in card:
        score = rounded[index] if 0 <= index < rounded.numel() else None
        if score is None or not bool(score >= kth):
            misses.append(index)
            if score is not None and torch.isfinite(score) and torch.isfinite(kth):
                ulps = _bf16_ulps(score, kth)
                worst = ulps if worst is None else max(worst, ulps)
    result["misses"] = misses
    result["matched"] = k - len(misses)
    result["worst_ulps"] = worst
    result["ok"] = not misses and result["unique"] == k
    return result


def prepared_own_segment(rows, shape, k=INDEX_TOPK):
    """True for a slab already split to ``(1, rows, k, dim)``.

    The wide allocation stays ``(1, 1, rows * k, dim)``. One row and a shared slab stay wide.
    """
    if type(rows) is not int or type(k) is not int or k < 1:
        raise ValueError("prepared segment needs integer rows and k")
    if len(shape) != 4:
        return False
    return rows > 1 and int(shape[0]) == 1 and int(shape[1]) == rows and int(shape[-2]) == k


def per_row_slab(rows, height, k=INDEX_TOPK):
    """True when ``height`` is one segment of ``k`` per row and more than one row is live.

    Shared keeps a single segment. One row stays on the wide concat, so both capture the default ops.
    """
    if type(rows) is not int or type(height) is not int or type(k) is not int or k < 1:
        raise ValueError("per-row slab needs integer rows, height and k")
    return rows > 1 and height == rows * k


def _sink_attention(scores, keys, sink):
    """Max-subtract softmax with a sink, then the weighted sum of ``keys``."""
    maximum = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
    probabilities = torch.exp(scores - maximum)
    denominator = probabilities.sum(dim=-1, keepdim=True) + torch.exp(sink - maximum)
    return torch.matmul(probabilities, keys) / denominator


def wide_segment_attention(q, cache, slab, mask, sink):
    """Softmax attention over the window concatenated with the whole slab.

    ``q`` is (rows, heads, dim), ``cache`` is (ring, dim), ``slab`` is (rows * k, dim),
    ``mask`` is (rows, heads, ring + rows * k) with 0 open and -inf closed. ``sink``
    broadcasts over (rows, heads, 1).
    """
    combined = torch.cat((cache, slab), dim=0)
    scores = torch.matmul(q, combined.transpose(0, 1)) * q.shape[-1] ** -0.5 + mask
    return _sink_attention(scores, combined, sink)


def own_segment_attention(q, cache, slab, mask, sink, k=INDEX_TOPK):
    """The same attention, scoring the window and each row's own segment.

    Other segments are closed. Columns inside a row's own segment may be closed too,
    and those keys must not move the output.
    """
    rows, heads, dim = q.shape
    ring = cache.shape[0]
    if slab.shape != (rows * k, dim) or mask.shape != (rows, heads, ring + rows * k):
        raise ValueError("own-segment attention needs one k-wide block per row")
    segment = slab.reshape(rows, k, dim)
    own_mask = torch.empty(rows, heads, k, dtype=mask.dtype, device=mask.device)
    for row in range(rows):
        own_mask[row] = mask[row, :, ring + row * k : ring + (row + 1) * k]
    scale = dim**-0.5
    scores = torch.cat(
        (
            torch.matmul(q, cache.transpose(0, 1)) * scale + mask[:, :, :ring],
            torch.matmul(q, segment.transpose(-1, -2)) * scale + own_mask,
        ),
        dim=-1,
    )
    maximum = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
    probabilities = torch.exp(scores - maximum)
    denominator = probabilities.sum(dim=-1, keepdim=True) + torch.exp(sink - maximum)
    numerator = torch.matmul(probabilities[..., :ring], cache) + torch.matmul(probabilities[..., ring:], segment)
    return numerator / denominator
