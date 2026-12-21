# SPDX-License-Identifier: Apache-2.0
"""Park a committed session in host memory and restore it later.

A request that does not share a long prefix with the live sequence is a
different conversation. The live KV is copied here before the reset, keyed by
its token prefix. A later request whose longest common prefix with a parked
session is at least ``QWEN38_DS41_SESSION_PARK_MIN`` tokens installs that copy
and then uses the prefix-resume path for the tail.

The switch is ``QWEN38_DS41_SESSION_SLOTS``. Unset or below 1 is off. The byte
cap is ``QWEN38_DS41_SESSION_PARK_GB`` (default 64) and counts tensor bytes plus
eight bytes per committed token id. Pager residency is not part of a snapshot.
"""

from __future__ import annotations


def slots():
    """How many parked sessions to keep. Unset, blank, or below 1 keeps none."""
    from .fidelity import env_int

    count = env_int("QWEN38_DS41_SESSION_SLOTS", 0)
    if count < 1:
        return 0
    return count


def enabled():
    return slots() > 0


def park_min():
    """Shortest parked prefix worth restoring. Unset or below 1 is 8192."""
    from .fidelity import env_int

    count = env_int("QWEN38_DS41_SESSION_PARK_MIN", 8192)
    if count < 1:
        return 8192
    return count


def park_cap_bytes():
    """Host byte cap for every parked session together. Unset or below 1 is 64 GiB."""
    from .fidelity import env_int

    gigabytes = env_int("QWEN38_DS41_SESSION_PARK_GB", 64)
    if gigabytes < 1:
        gigabytes = 64
    return gigabytes << 30


def compressed_payload_bytes(length, sources):
    """Bytes of the used compressed KV and index-key prefix.

    ``sources`` is ``(ratio, head_dim, index_dim)`` per KV source. A ratio-2
    source stores one row per two tokens. Values are bf16, two bytes each.
    """
    total = 0
    length = int(length)
    for ratio, head_dim, index_dim in sources:
        rows = length // int(ratio)
        total += rows * (int(head_dim) + int(index_dim)) * 2
    return total


def ring_snapshot_bytes(layers, ring, head_dim, copies=1):
    """Bytes of one bf16 raw-ring copy, or ``copies`` of them (prompt marks)."""
    return int(layers) * int(ring) * int(head_dim) * 2 * int(copies)


def _allocated_rows(capacity, ratio):
    """Match ``device_compressed.source_rows``: tile aligned and at least top-k."""
    capacity = int(capacity)
    ratio = int(ratio)
    return max(512, ((capacity // ratio + 31) // 32) * 32)


def allocated_compressed_bytes(capacity, sources):
    """Bytes ``push`` and ``pull`` move: the full device allocation, not the prefix."""
    total = 0
    for ratio, head_dim, index_dim in sources:
        rows = _allocated_rows(capacity, ratio)
        total += rows * (int(head_dim) + int(index_dim)) * 2
    return total


class Parked:
    def __init__(self, tokens, state, nbytes, stamp):
        self.tokens = tokens
        self.state = state
        self.nbytes = int(nbytes)
        self.stamp = int(stamp)


class SessionPark:
    """LRU store. Mutations land only when the new snapshot fits."""

    def __init__(self):
        self.entries = []
        self._stamp = 0

    @property
    def nbytes(self):
        return sum(entry.nbytes for entry in self.entries)

    def best(self, ids, minimum):
        """Parked session with the longest prefix of ``ids``, if it reaches ``minimum``.

        An equal length keeps the newest stamp.
        """
        from .session_lcp import common_prefix_len

        minimum = int(minimum)
        winner = None
        best_len = -1
        best_stamp = -1
        for entry in self.entries:
            length = common_prefix_len(entry.tokens, ids)
            if length < minimum:
                continue
            if length > best_len or (length == best_len and entry.stamp > best_stamp):
                winner = entry
                best_len = length
                best_stamp = entry.stamp
        return winner

    def park(self, tokens, state, nbytes, *, protect=None, cap=None, limit=None):
        """Store ``state`` under ``tokens``. False leaves the store untouched.

        ``protect`` is never evicted. A protected entry with the same tokens is
        left in place so the caller can pop and restore it. A same-token entry
        that is not protected is replaced.
        """
        tokens = tuple(tokens)
        nbytes = int(nbytes)
        if not tokens or nbytes < 0:
            return False
        if cap is None:
            cap = park_cap_bytes()
        if limit is None:
            limit = slots()
        cap = int(cap)
        limit = int(limit)
        if limit < 1 or cap < 1 or nbytes > cap:
            return False
        if protect is not None and tuple(getattr(protect, "tokens", ())) == tokens:
            return False
        working = [
            entry
            for entry in self.entries
            if not (entry.tokens == tokens and entry is not protect)
        ]
        while len(working) >= limit or sum(entry.nbytes for entry in working) + nbytes > cap:
            victims = [entry for entry in working if entry is not protect]
            if not victims:
                return False
            victim = min(victims, key=lambda entry: entry.stamp)
            working.remove(victim)
        self._stamp += 1
        working.append(Parked(tokens, state, nbytes, self._stamp))
        self.entries = working
        return True

    def pop(self, parked):
        self.entries = [entry for entry in self.entries if entry is not parked]


def tree_nbytes(value):
    """Tensor storage in a snapshot. Python objects and token ids are not counted."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return 0
    numel = getattr(value, "numel", None)
    element_size = getattr(value, "element_size", None)
    if callable(numel) and callable(element_size):
        return int(numel()) * int(element_size())
    if isinstance(value, dict):
        return sum(tree_nbytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tree_nbytes(item) for item in value)
    return 0


def _clone(value):
    """CPU copy. Scalars pass through. Anything else is refused."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    detach = getattr(value, "detach", None)
    if callable(detach):
        cloned = detach()
        cpu = getattr(cloned, "cpu", None)
        if callable(cpu):
            cloned = cpu()
        clone = getattr(cloned, "clone", None)
        if callable(clone):
            return clone()
        return cloned
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        cloned = [_clone(item) for item in value]
        return type(value)(cloned) if isinstance(value, tuple) else cloned
    raise TypeError("session park cannot copy %s" % type(value).__name__)


def _drain(engine):
    trace = getattr(engine, "trace", None)
    drain = getattr(trace, "drain_inflight", None)
    if not callable(drain):
        base = getattr(engine, "base", None)
        drain = getattr(getattr(base, "trace", None), "drain_inflight", None)
    if callable(drain):
        drain()


def _trace_plans(engine):
    """Prefill and decode plans, same membership as ``LiveDecodeTrace.drain_inflight``."""
    trace = getattr(engine, "trace", None)
    if trace is None:
        return []
    seen = set()
    plans = []

    def add(plan):
        if plan is None or id(plan) in seen:
            return
        seen.add(id(plan))
        plans.append(plan)

    if getattr(trace, "prefill_engine", None) is not None:
        prefill = trace.prefill_engine
        add(getattr(prefill, "plan", prefill))
    row_engines = getattr(trace, "row_engines", None) or {}
    if row_engines:
        for row_engine in row_engines.values():
            add(getattr(row_engine, "plan", row_engine))
    elif getattr(trace, "engine", None) is not None:
        row_engine = trace.engine
        add(getattr(row_engine, "plan", row_engine))
    return plans


def _prepare_pull_holders(state):
    """Host compressors and indexers ``pull`` assigns into. Decode never creates them."""
    args = state.args
    for layer in state.kv:
        state._indexer(layer)
        if layer not in state.compressors:
            from .indexer import HostCompressor

            ratio = int(args.compress_ratios[layer])
            state.compressors[layer] = HostCompressor.from_weights(
                state.weights, layer, ratio, args.norm_eps
            )
        compressor = state.compressors[layer]
        if int(getattr(compressor, "ratio", 1)) == 2 and getattr(compressor, "kv_state", None) is None:
            import torch

            ratio = int(compressor.ratio)
            head = int(args.head_dim)
            compressor.kv_state = torch.zeros(1, ratio, head)
            compressor.score_state = torch.full((1, ratio, head), float("-inf"))


def refresh_compressed_host(engine):
    """Copy device compressed rows back into the host record. No-op when decode is not live."""
    drive = engine.drive
    if not getattr(drive, "device_compressed_live", False):
        return
    device = getattr(drive, "device_compressed", None)
    state = getattr(drive, "compressed_state", None)
    pull = getattr(device, "pull", None)
    if state is None or not callable(pull):
        raise RuntimeError("device compressed state cannot be pulled")
    _prepare_pull_holders(state)
    for plan in _trace_plans(engine):
        cards = getattr(plan, "cards", None)
        sync = getattr(cards, "sync", None)
        if callable(sync):
            sync()
    pull(state, int(drive.next_position))


def snapshot_compressed(state):
    """CPU copy of the used compressed prefix. Weights and frequencies stay put."""
    if state is None:
        return None
    kv = {}
    for layer, cache in getattr(state, "kv", {}).items():
        view = cache.view() if hasattr(cache, "view") else None
        kv[layer] = None if view is None else _clone(view)
    indexers = {}
    for layer, indexer in getattr(state, "indexers", {}).items():
        store = getattr(indexer, "key_store", None)
        view = store.view() if store is not None and hasattr(store, "view") else None
        indexers[layer] = None if view is None else _clone(view)
    compressors = {}
    for layer, compressor in getattr(state, "compressors", {}).items():
        compressors[layer] = {
            "kv_state": _clone(getattr(compressor, "kv_state", None)),
            "score_state": _clone(getattr(compressor, "score_state", None)),
            "next_position": int(getattr(compressor, "next_position", 0)),
        }
    return {
        "kv": kv,
        "indexers": indexers,
        "compressors": compressors,
        "next_positions": _clone(dict(getattr(state, "next_positions", {}) or {})),
        "source_positions": _clone(dict(getattr(state, "source_positions", {}) or {})),
        "index_positions": _clone(dict(getattr(state, "index_positions", {}) or {})),
        "selections": _clone(dict(getattr(state, "selections", {}) or {})),
        "candidates": _clone(getattr(state, "candidates", None)),
        "candidate_position": _clone(getattr(state, "candidate_position", None)),
        "last_ids": _clone(dict(getattr(state, "last_ids", {}) or {})),
    }


def install_compressed(state, saved):
    """Replace the host prefix. ``reset`` hides the old rows before the copy is appended."""
    if state is None or saved is None:
        return
    state.reset()
    for layer, rows in saved["kv"].items():
        cache = getattr(state, "kv", {}).get(layer)
        if cache is None or rows is None:
            continue
        cache.append(rows)
    for layer, rows in saved["indexers"].items():
        indexer = getattr(state, "indexers", {}).get(layer)
        if indexer is None:
            getter = getattr(state, "_indexer", None)
            indexer = getter(layer) if callable(getter) else None
        store = None if indexer is None else getattr(indexer, "key_store", None)
        if store is None or rows is None:
            continue
        indexer.keys = store.append(rows)
    for layer, saved_compressor in saved["compressors"].items():
        compressor = getattr(state, "compressors", {}).get(layer)
        if compressor is None:
            continue
        kv_state = saved_compressor["kv_state"]
        score_state = saved_compressor["score_state"]
        compressor.kv_state = None if kv_state is None else _clone(kv_state)
        compressor.score_state = None if score_state is None else _clone(score_state)
        compressor.next_position = int(saved_compressor["next_position"])
    state.next_positions = dict(saved["next_positions"])
    state.source_positions = dict(saved["source_positions"])
    state.index_positions = dict(saved["index_positions"])
    state.selections = _clone(saved["selections"])
    state.candidates = _clone(saved["candidates"])
    state.candidate_position = saved["candidate_position"]
    state.last_ids = _clone(saved["last_ids"])
    ensure = getattr(state, "_ensure_frequencies", None)
    if callable(ensure):
        furthest = 1
        for value in state.next_positions.values():
            furthest = max(furthest, int(value))
        ensure(furthest)


def _snapshot_hash(drive, position):
    hash_state = getattr(drive, "hash_state", None)
    cache = getattr(hash_state, "cache", None)
    if cache is None or int(position) <= 0:
        return None
    rows = min(int(position), int(cache.shape[1]))
    if rows <= 0:
        return None
    return _clone(cache[:, :rows])


def _install_hash(drive, prefix, position):
    hash_state = getattr(drive, "hash_state", None)
    cache = getattr(hash_state, "cache", None)
    if cache is None or prefix is None or int(position) <= 0:
        return
    rows = min(int(prefix.shape[1]), int(cache.shape[1]), int(position))
    if rows <= 0:
        return
    cache[:, :rows] = prefix[:, :rows]


def _snapshot_marks(marks):
    if marks is None:
        return None
    # A parked conversation keeps its stride copies. They ride in this snapshot
    # and count toward the park cap through the ring bytes. The stride budget
    # is not applied again on restore, or the early copies would disappear.
    stride = []
    for mark in getattr(marks, "stride", ()):
        stride.append(
            {
                "position": int(mark["position"]),
                "rings": _clone(mark["rings"]),
                "nbytes": int(mark.get("nbytes", 0)),
            }
        )
    return {
        "limit": int(marks.limit),
        "marks": [
            {"position": int(mark["position"]), "rings": _clone(mark["rings"])} for mark in marks.marks
        ],
        "stride": stride,
    }


def _install_marks(engine, saved):
    if not saved:
        return
    from .session_lcp import PrefixMarks, publish_stride_gauges

    marks = PrefixMarks(limit=int(saved.get("limit", 8)))
    for mark in saved.get("marks", ()):
        marks.add(mark["position"], mark["rings"])
    stride = []
    for mark in saved.get("stride", ()):
        stride.append(
            {
                "position": int(mark["position"]),
                "rings": mark["rings"],
                "nbytes": int(mark.get("nbytes", 0)),
            }
        )
    stride.sort(key=lambda mark: int(mark["position"]))
    marks.stride = stride
    engine._prefix_marks = marks
    publish_stride_gauges(marks)


def capture_device(engine):
    """Host copy of the committed device session. Raises when the copy cannot be taken.

    Draft rings are not read. The drafter is reset on restore, same as a prefix rollback.
    """
    _drain(engine)
    drive = engine.drive
    next_position = getattr(drive, "next_position", None)
    if next_position is not None and int(next_position) != int(engine.position):
        raise RuntimeError("session park refused a torn sequence")
    if getattr(drive, "device_compressed_live", False):
        refresh_compressed_host(engine)
    state = getattr(drive, "compressed_state", None)
    blocks = getattr(getattr(drive, "model", None), "blocks", None)
    rings = None
    if blocks:
        from .session_lcp import capture_rings

        rings = capture_rings(drive)
    pending = getattr(engine, "pending", None)
    prediction = getattr(engine, "prediction", None)
    payload = {
        "position": int(engine.position),
        "pending": None if pending is None else int(pending),
        "prediction": None if prediction is None else int(prediction),
        "compressed": snapshot_compressed(state),
        "rings": rings,
        "marks": _snapshot_marks(getattr(engine, "_prefix_marks", None)),
        "hash_prefix": _snapshot_hash(drive, engine.position),
    }
    payload["nbytes"] = tree_nbytes(payload)
    return payload


def restore_device(engine, saved):
    """Install a parked device session. ``reset`` drops the live sequence first."""
    _drain(engine)
    engine.reset()
    drive = engine.drive
    state = getattr(drive, "compressed_state", None)
    if state is not None and saved.get("compressed") is not None:
        install_compressed(state, saved["compressed"])
    position = int(saved["position"])
    _install_hash(drive, saved.get("hash_prefix"), position)
    rings = saved.get("rings")
    if rings:
        from .session_lcp import restore_rings

        restore_rings(drive, rings)
    _install_marks(engine, saved.get("marks"))
    drive.next_position = position
    engine.position = position
    engine.pending = saved.get("pending")
    engine.prediction = saved.get("prediction")
    if not getattr(drive, "device_compressed_live", False):
        return
    device = getattr(drive, "device_compressed", None)
    push = getattr(device, "push", None)
    if state is None or not callable(push):
        raise RuntimeError("device compressed state cannot be restored")
    push(state, position)
    for plan in _trace_plans(engine):
        cards = getattr(plan, "cards", None)
        seed = getattr(cards, "seed", None)
        if callable(seed):
            seed(state, position)
