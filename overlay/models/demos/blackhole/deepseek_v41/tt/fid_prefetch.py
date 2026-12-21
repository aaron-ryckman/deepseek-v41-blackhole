# SPDX-License-Identifier: Apache-2.0
"""Idle-only expert prefetch. Off unless ``QWEN38_DS41_FID_PREFETCH=idle``.

Missed experts run from a cut-down copy until their page arrives. Copying one
page takes about a millisecond and a layer step is about half of that, so
preloading every prediction costs more than it saves. This queue is drained
only while the pager has no demanded load, at most a few pages per token, and
a demanded load is never placed behind a prefetch in the copy queue.

An in-flight copy cannot be cancelled. The pager therefore starts one prefetch
page at a time and will not start the next if a demand has appeared. A demand
that arrives during that single copy waits for it to finish (about one page),
then goes next. The per-step budget caps how many such copies a token may start.

The pager calls ``enqueue_idle`` and ``drain_idle`` to manage these predictions.

Predictor v1 is history: experts picked on recent tokens at the target layer
that are not resident. Source tag ``history``.

Router-ahead (``QWEN38_DS41_FID_PREFETCH_ROUTER=1``, and only then) scores
layer ``L+k`` on the device from layer L's pre-gate residual. ``k`` is
``QWEN38_DS41_FID_PREFETCH_LEAD`` (default 1). The host reads the top-6 ids
once per token, beside the route read, and enqueues the ones that are not
resident with source ``router`` at ``ROUTER_PRIORITY``, which is above any
history priority. The matmul stays on the card. This module only queues and
counts. With the router switch off, or without idle prefetch, nothing here
is tagged ``router``.
"""

from __future__ import annotations

from collections import deque
from threading import Lock

from .fidelity import COUNTERS, env_int, env_str, router_prefetch_enabled, stats_enabled

_MODE = "QWEN38_DS41_FID_PREFETCH"
_MAX = "QWEN38_DS41_FID_PREFETCH_MAX"
_TTL = "QWEN38_DS41_FID_PREFETCH_TTL"
_LEAD = "QWEN38_DS41_FID_PREFETCH_LEAD"
# History priority is at most 1 (the newest token) plus a layer tie-break under
# 0.01. Router predictions drain first.
ROUTER_PRIORITY = 2.0
_LOCK = Lock()
# (priority, sequence, step, layer, expert, source). High priority drains first.
_items = []
_index = {}
_live = set()
# Source of a drained page, then of a live page, so a hit can be split.
_issued_source = {}
_live_source = {}
_step = 0
_sequence = 0


def prefetch_enabled():
    """True only for the idle mode. Any other value, including unset, is off."""
    return env_str(_MODE, "off") == "idle"


def _limit():
    value = env_int(_MAX, 64)
    return value if value > 0 else 0


def _ttl():
    value = env_int(_TTL, 8)
    return value if value > 0 else 0


def prefetch_lead():
    """How many layers ahead the device gate scores. Less than 1 is 1.

    The value is read when the decode plan is built. A trace captured with
    one lead keeps that lead until the plan is built again.
    """
    value = env_int(_LEAD, 1)
    return value if value >= 1 else 1


def fresh_router_ids(ids, skip):
    """Expert ids worth queueing, in order, dropping sentinels and duplicates."""
    fresh = []
    seen = set(skip)
    for expert in ids:
        if isinstance(expert, bool):
            continue
        try:
            expert = int(expert)
        except (TypeError, ValueError):
            continue
        if expert < 0 or expert >= 384 or expert in seen:
            continue
        seen.add(expert)
        fresh.append(expert)
    return fresh


def note_router_read(valid_ids, wait_ms):
    """Count ids brought back and the host wait on that read. Off mode ignores both."""
    if not router_prefetch_enabled():
        return
    if valid_ids:
        _count("prefetch_router_ids", int(valid_ids))
    if wait_ms and wait_ms > 0:
        _count("prefetch_router_ms", float(wait_ms))


def _count(name, amount=1):
    """Record a counter when stats are on, or whenever this switch is on."""
    if amount <= 0:
        return
    if not (prefetch_enabled() or stats_enabled()):
        return
    COUNTERS.add(**{name: amount})


def _drop_stale(now, ttl):
    """Caller holds ``_LOCK``. Returns how many entries were removed."""
    if ttl <= 0 or not _items:
        return 0
    kept = []
    dropped = 0
    for item in _items:
        if now - item[2] >= ttl:
            _index.pop((item[3], item[4]), None)
            dropped += 1
        else:
            kept.append(item)
    if dropped:
        _items[:] = kept
    return dropped


def _accept(layer, expert, source, priority, now):
    """Insert or refresh one expert. Caller holds ``_LOCK`` and has dropped stale rows."""
    global _sequence
    key = (layer, expert)
    current = _index.get(key)
    if current is not None:
        # Keep the higher priority. A repeat still refreshes the step so the
        # page is not dropped for age while it is being predicted again.
        kept_priority = current[0] if current[0] >= priority else priority
        kept_source = current[5] if current[0] >= priority else source
        if kept_priority != current[0] or current[2] != now or kept_source != current[5]:
            refreshed = (kept_priority, current[1], now, layer, expert, kept_source)
            _items[_items.index(current)] = refreshed
            _index[key] = refreshed
        return False
    if len(_items) >= _limit():
        if not _items:
            return False
        worst = min(_items, key=lambda item: (item[0], -item[1]))
        if priority <= worst[0]:
            return False
        _items.remove(worst)
        _index.pop((worst[3], worst[4]), None)
        _count("prefetch_dropped")
    _sequence += 1
    item = (float(priority), _sequence, now, layer, expert, source)
    _items.append(item)
    _index[key] = item
    return True


def enqueue_idle(layer, expert_ids, source, priority=0.0):
    """Queue experts to copy when the pager is idle.

    Returns how many were newly accepted. Duplicates already queued are kept
    and do not count again. Off mode accepts nothing and does not count.
    """
    if not prefetch_enabled():
        return 0
    try:
        layer = int(layer)
        priority = float(priority)
    except (TypeError, ValueError):
        return 0
    if layer < 0 or priority != priority:
        return 0
    source = str(source)
    accepted = 0
    with _LOCK:
        now = _step
        dropped = _drop_stale(now, _ttl())
        if dropped:
            _count("prefetch_dropped", dropped)
        for expert in expert_ids:
            try:
                expert = int(expert)
            except (TypeError, ValueError):
                continue
            if expert < 0 or expert >= 384:
                continue
            if _accept(layer, expert, source, priority, now):
                accepted += 1
        if accepted:
            _count("prefetch_enqueued", accepted)
    return accepted


def drain_idle(budget_pages):
    """Pop up to ``budget_pages`` entries, highest priority first.

    Each popped page counts as issued. Off mode returns an empty list.
    """
    if not prefetch_enabled():
        return []
    try:
        budget = int(budget_pages)
    except (TypeError, ValueError):
        return []
    if budget <= 0:
        return []
    chosen = []
    with _LOCK:
        now = _step
        dropped = _drop_stale(now, _ttl())
        if dropped:
            _count("prefetch_dropped", dropped)
        _items.sort(key=lambda item: (-item[0], item[1]))
        while _items and len(chosen) < budget:
            priority, sequence, step, layer, expert, source = _items.pop(0)
            _index.pop((layer, expert), None)
            _issued_source[(layer, expert)] = source
            chosen.append((layer, expert))
        if chosen:
            _count("prefetch_issued", len(chosen))
    return chosen


def has_idle():
    """True when a drain would return at least one page."""
    if not prefetch_enabled():
        return False
    with _LOCK:
        now = _step
        dropped = _drop_stale(now, _ttl())
        if dropped:
            _count("prefetch_dropped", dropped)
        return bool(_items)


def note_step():
    """Advance the staleness clock by one token. Off mode does not move it."""
    global _step
    if not prefetch_enabled():
        return 0
    with _LOCK:
        _step += 1
        dropped = _drop_stale(_step, _ttl())
    if dropped:
        _count("prefetch_dropped", dropped)
    return _step


def note_installed(layer, expert):
    """The pager published this prefetched page. It is live until a hit or an eviction."""
    if not prefetch_enabled():
        return
    key = (int(layer), int(expert))
    with _LOCK:
        _live.add(key)
        source = _issued_source.pop(key, None)
        if source is not None:
            _live_source[key] = source


def note_demand(layer, expert):
    """Count a hit when a demanded expert was prefetched and is still live.

    Returns True when this call counted the hit.
    """
    if not prefetch_enabled():
        return False
    key = (int(layer), int(expert))
    with _LOCK:
        if key not in _live:
            return False
        _live.remove(key)
        source = _live_source.pop(key, None)
    _count("prefetch_hits")
    if source == "router":
        _count("prefetch_hits_router")
    return True


def note_evicted(layer, expert):
    """Count a waste when a live prefetched page leaves without having been demanded."""
    if not prefetch_enabled():
        return False
    key = (int(layer), int(expert))
    with _LOCK:
        if key not in _live:
            return False
        _live.remove(key)
        _live_source.pop(key, None)
    _count("prefetch_wasted")
    return True


def note_wasted(layer, expert):
    """An issued page was not installed, or was dropped before a demand saw it."""
    if note_evicted(layer, expert):
        return True
    if not prefetch_enabled():
        return False
    with _LOCK:
        _issued_source.pop((int(layer), int(expert)), None)
    _count("prefetch_wasted")
    return True


def reset_idle():
    """Clear the queue, the step clock, and the live set. Tests use this."""
    global _step, _sequence
    with _LOCK:
        _items.clear()
        _index.clear()
        _live.clear()
        _issued_source.clear()
        _live_source.clear()
        _step = 0
        _sequence = 0


class HistoryAhead:
    """Recent picks at layer ``L+k`` that are not resident.

    History is the experts this layer actually routed on earlier tokens, newest
    first. Nothing here reads a future pick or a device tensor.
    """

    def __init__(self, n_layers, window=8):
        layers = int(n_layers)
        if layers < 1:
            raise ValueError("n_layers must be positive")
        width = int(window)
        if width < 1:
            raise ValueError("window must be positive")
        self.n_layers = layers
        self.window = width
        self._rows = [deque(maxlen=width) for _ in range(layers)]

    def observe(self, layer, expert_ids):
        layer = int(layer)
        if layer < 0 or layer >= self.n_layers:
            return
        self._rows[layer].append(tuple(int(expert) for expert in expert_ids))

    def predict(self, layer, resident, k=1, limit=6):
        """Experts picked recently at ``layer + k``, skipping ``resident``.

        Each result is ``(expert, priority)``. Priority is ``1 / age``, where
        age 1 is the newest stored token. The pager's token-end hook calls this
        with ``k=1`` and also reads layer 0 through ``predict_layer``.
        """
        return self.predict_layer(int(layer) + int(k), resident, limit=limit)

    def predict_layer(self, layer, resident, limit=6):
        layer = int(layer)
        if layer < 0 or layer >= self.n_layers:
            return []
        resident = set(resident)
        seen = set()
        found = []
        width = max(1, int(limit))
        for age, row in enumerate(reversed(self._rows[layer]), start=1):
            for expert in row:
                if expert in seen or expert in resident:
                    continue
                seen.add(expert)
                found.append((expert, 1.0 / age))
                if len(found) >= width:
                    return found
        return found
