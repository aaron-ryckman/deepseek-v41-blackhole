# SPDX-License-Identifier: Apache-2.0
"""Longest-common-prefix resume for a DS41 session.

The raw ring is a sliding window. A ratio-2 compressor only finishes a row on
an odd token, so a resume position is even. A short rewind can stay on the
live ring. A longer one restores a saved ring copy and prefills the gap.
Prompt-end copies are the newest eight. Stride copies, when
QWEN38_DS41_PREFIX_MARK_STRIDE is at least 2, sit on a fixed token spacing
inside a host byte budget so an early rewrite does not start again at zero.
Draft rings are not restored: the drafter is reset and refills.
"""

from __future__ import annotations

MARK_LIMIT = 8


def enabled():
    from .fidelity import env_on

    return env_on("QWEN38_DS41_SESSION_LCP")


def common_prefix_len(committed, ids):
    """How far ``ids`` repeats ``committed`` from the start."""
    limit = min(len(committed), len(ids))
    index = 0
    while index < limit and committed[index] == ids[index]:
        index += 1
    return index


def align_keep(keep):
    """Highest even position at or below ``keep``. Ratio 2 has one global pair."""
    keep = int(keep)
    if keep <= 0:
        return 0
    return keep - (keep % 2)


def _history_overwritten(current, resume, window, ring):
    """True when a write in ``[resume, current)`` replaced a slot the resume still reads.

    Starting a token at ``resume`` reads positions ``[resume - window + 1, resume)``.
    The write of ``resume`` itself is new, so it is not part of that history.
    """
    if resume < 0 or resume > current or window < 1 or ring < 1:
        return True
    oldest = resume - window + 1
    if oldest < 0:
        oldest = 0
    for written in range(resume, current):
        slot = written % ring
        if resume <= 0:
            continue
        offset = (resume - 1 - slot) % ring
        held = resume - 1 - offset
        if oldest <= held < resume:
            return True
    return False


def ring_drop_limit(window, ring):
    """Most tokens a full ring can drop and still answer the next token.

    The walk is the specification. A ring the size of the window can drop one
    token. The served MTP ring (160) over a 128-token window can drop 33.
    """
    window, ring = int(window), int(ring)
    if window < 1 or ring < 1:
        return 0
    current = window + ring
    limit = 0
    for drop in range(0, ring + 2):
        if _history_overwritten(current, current - drop, window, ring):
            break
        limit = drop
    return limit


def choose_resume(position, keep, window, ring, mark_positions):
    """Where KV can resume, and whether that is the live ring or a saved mark.

    Returns ``(position, "ring"|"mark")`` or ``(0, "reset")``. ``position`` is
    the number of tokens already in KV, not a pending token past that.
    """
    position = int(position)
    keep = int(keep)
    if keep > position:
        keep = position
    aligned = align_keep(keep)
    if aligned <= 0 or position < aligned:
        return 0, "reset"
    if position - aligned <= ring_drop_limit(window, ring):
        return aligned, "ring"
    best = 0
    for mark in mark_positions:
        mark = int(mark)
        if 0 < mark <= aligned and mark > best:
            best = mark
    if best:
        return best, "mark"
    return 0, "reset"


class PrefixMarks:
    """Ring copies a resume can restore.

    ``marks`` is the newest prompt-end copies, capped by count. ``stride`` is
    the long-range copies, capped by bytes. The deepest position at or below
    the cut wins. A stride copy at the same position wins over a prompt copy.
    """

    def __init__(self, limit=MARK_LIMIT):
        if limit < 1:
            raise ValueError("prefix mark limit must be positive")
        self.limit = int(limit)
        self.marks = []
        self.stride = []

    def add(self, position, rings):
        position = int(position)
        if position <= 0 or rings is None:
            return
        self.marks = [mark for mark in self.marks if mark["position"] != position]
        self.marks.append({"position": position, "rings": rings})
        if len(self.marks) > self.limit:
            self.marks = self.marks[-self.limit :]

    def add_stride(self, position, rings, nbytes, budget):
        """Keep one stride copy. Evict the oldest copies until ``budget``.

        A copy that cannot fit alone is refused, and copies that already fit
        stay. Replacing a position that still cannot fit after eviction leaves
        the previous list in place.
        """
        position = int(position)
        nbytes = int(nbytes)
        budget = int(budget)
        if position <= 0 or rings is None or nbytes <= 0 or budget < 1 or nbytes > budget:
            return False
        others = [mark for mark in self.stride if int(mark["position"]) != position]
        fresh = {"position": position, "rings": rings, "nbytes": nbytes}
        ordered = sorted(others, key=lambda mark: int(mark["position"]))
        ordered.append(fresh)
        ordered.sort(key=lambda mark: int(mark["position"]))
        while ordered and sum(int(mark["nbytes"]) for mark in ordered) > budget:
            if ordered[0] is fresh:
                return False
            del ordered[0]
        self.stride = ordered
        return True

    def drop_after(self, position):
        """Drop copies from a timeline this resume discarded."""
        position = int(position)
        self.marks = [mark for mark in self.marks if int(mark["position"]) <= position]
        self.stride = [mark for mark in self.stride if int(mark["position"]) <= position]

    def is_stride(self, position):
        position = int(position)
        return any(int(mark["position"]) == position for mark in self.stride)

    def stride_bytes(self):
        return sum(int(mark["nbytes"]) for mark in self.stride)

    def positions(self):
        # Prompt order first, so an empty stride pool matches the oldest list.
        seen = set()
        ordered = []
        for mark in list(self.marks) + list(self.stride):
            position = int(mark["position"])
            if position in seen:
                continue
            seen.add(position)
            ordered.append(position)
        return ordered

    def rings_for(self, position):
        position = int(position)
        for mark in reversed(self.stride):
            if int(mark["position"]) == position:
                return mark["rings"]
        for mark in reversed(self.marks):
            if int(mark["position"]) == position:
                return mark["rings"]
        return None


def trim_host_compressed(state, position):
    """Hide compressed rows at and after ``position``. No-op when host is behind.

    Live decode leaves the host at the last prompt, so a mark inside the
    generated span cannot be rebuilt from the host. The caller then keeps the
    device rows and only shortens the length mask.
    """
    if state is None:
        return False
    positions = getattr(state, "next_positions", None)
    if not isinstance(positions, dict) or not positions:
        return False
    position = int(position)
    if any(value < position for value in positions.values()):
        return False
    ratios = state.args.compress_ratios
    for layer in positions:
        positions[layer] = position
    for layer, cache in getattr(state, "kv", {}).items():
        _shorten(cache, position // _ratio(ratios, layer))
    for layer, owner in getattr(state, "indexers", {}).items():
        store = getattr(owner, "key_store", None)
        _shorten(store, position // _ratio(ratios, layer))
        owner.keys = store.view() if store is not None and getattr(store, "length", 0) else None
    for compressor in getattr(state, "compressors", {}).values():
        compressor.next_position = position
    last = position - 1
    for layer in list(getattr(state, "source_positions", {})):
        state.source_positions[layer] = last
    for layer in list(getattr(state, "index_positions", {})):
        state.index_positions[layer] = last
    if getattr(state, "candidate_position", None) is not None:
        state.candidate_position = last
    return True


def _ratio(ratios, layer):
    ratio = int(ratios[layer])
    return ratio if ratio else 1


def _shorten(cache, length):
    if cache is not None and getattr(cache, "length", 0) > length:
        cache.length = length


def _geometry(drive):
    blocks = getattr(getattr(drive, "model", None), "blocks", None)
    if not blocks:
        return None
    config = blocks[0].attention.config
    window = int(config.window_size)
    ring = int(config.ring_size)
    if window < 1 or ring < 1:
        return None
    return window, ring


def capture_rings(drive):
    """CPU copy of each layer's raw ring. Raises when a shard cannot be read."""
    import ttnn

    mesh = getattr(drive, "mesh", None)
    if mesh is not None:
        ttnn.synchronize_device(mesh)
    rings = []
    for block in drive.model.blocks:
        shards = ttnn.get_device_tensors(block.attention.cache)
        if not shards:
            raise RuntimeError("attention ring has no device shard")
        rings.append(ttnn.to_torch(shards[0]).cpu().clone())
    return rings


def restore_rings(drive, rings):
    blocks = list(drive.model.blocks)
    if len(blocks) != len(rings):
        raise RuntimeError("ring snapshot layer count differs")
    for block, ring in zip(blocks, rings):
        block.attention.copy_host(ring, block.attention.cache)


def _invalidate_lengths(drive):
    cards = getattr(drive, "device_compressed", None)
    if cards is None:
        return
    if hasattr(cards, "lengths"):
        cards.lengths = {}
    if hasattr(cards, "valid_lengths"):
        cards.valid_lengths = {}


def _forget_window(drive):
    shared = getattr(drive, "shared_attention_inputs", None)
    forget = getattr(shared, "forget_window", None)
    if forget is not None:
        forget()


def _rewind(drive, position):
    """Point the drive at ``position`` without wiping the ring or the pager."""
    drive.next_position = int(position)
    trim_host_compressed(getattr(drive, "compressed_state", None), position)
    _invalidate_lengths(drive)
    _forget_window(drive)


def marks_enabled():
    """True when a prompt boundary should keep a ring copy.

    Prefix resume takes the marks. Session parking takes them too, so a
    restored conversation can roll back to its prompt boundary.
    """
    if enabled():
        return True
    from .session_park import enabled as slots_enabled

    return slots_enabled()


def stride_tokens():
    """Token spacing of the long-range copies. Below 2, and a bad value, are off.

    An odd spacing is stored on the even token at or below it. The ratio-2
    compressor finishes a row only on an odd token, same as a prompt mark.
    """
    from .fidelity import env_int

    try:
        raw = env_int("QWEN38_DS41_PREFIX_MARK_STRIDE", 0)
    except ValueError:
        return 0
    if raw < 2:
        return 0
    return align_keep(raw)


def mark_budget_bytes():
    """Host bytes for stride copies. Unset, blank, and a value below 1 are 1 GiB.

    Prompt-end copies are not charged here. The unit is whole gigabytes
    because the switch is read as an integer, same as the park cap.
    """
    from .fidelity import env_int

    try:
        gigabytes = env_int("QWEN38_DS41_PREFIX_MARK_GB", 1)
    except ValueError:
        gigabytes = 1
    if gigabytes < 1:
        gigabytes = 1
    return int(gigabytes) << 30


def stride_due(position, stride, last):
    """Even landing to snapshot, or 0 when this position is not a new stride.

    The stored position is the ring that exists now. A chunk that jumps past a
    boundary does not invent the skipped position: that ring was overwritten.
    An odd position is not rounded down, because the ring already holds it.
    """
    position = int(position)
    stride = int(stride)
    last = int(last)
    if stride < 2 or position < stride or position % 2:
        return 0
    if position - last < stride:
        return 0
    return position


def ring_nbytes(rings):
    """Bytes of a captured ring list. A ring without a size contributes nothing."""
    total = 0
    for ring in rings or ():
        direct = getattr(ring, "nbytes", None)
        if type(direct) is int:
            total += direct
            continue
        numel = getattr(ring, "numel", None)
        element_size = getattr(ring, "element_size", None)
        if callable(numel) and callable(element_size):
            total += int(numel()) * int(element_size())
    return total


def _capture_mark_rings(engine):
    hook = getattr(engine, "capture_prefix_rings", None)
    if callable(hook):
        return hook()
    return capture_rings(engine.drive)


def publish_stride_gauges(marks):
    """Publish how many stride copies are held. Hidden until the stride is on."""
    if stride_tokens() <= 0:
        return
    from .fidelity import COUNTERS, note_counter_error

    try:
        COUNTERS.prefix_marks_stride_kept = 0 if marks is None else len(marks.stride)
        COUNTERS.prefix_marks_bytes = 0 if marks is None else int(marks.stride_bytes())
    except Exception:
        note_counter_error("session_lcp")


def note_stride(engine):
    """Snapshot the current even position when it is at least one stride past the last.

    Returns before any device read when the stride is off, so the off path does
    not sync the mesh. Decode does not call this: the host compressed rows stop
    at the prompt, and a mark inside the generated span cannot be rebuilt.
    """
    if not marks_enabled() or stride_tokens() <= 0:
        return
    from .fidelity import note_counter_error

    try:
        if getattr(engine, "pending", None) is not None:
            return
        stride = stride_tokens()
        marks = getattr(engine, "_prefix_marks", None)
        if marks is None:
            marks = PrefixMarks()
            engine._prefix_marks = marks
        last = int(marks.stride[-1]["position"]) if marks.stride else 0
        due = stride_due(engine.position, stride, last)
        if due <= 0 or marks.is_stride(due):
            return
        rings = _capture_mark_rings(engine)
        nbytes = ring_nbytes(rings)
        if nbytes <= 0:
            return
        if marks.add_stride(due, rings, nbytes, mark_budget_bytes()):
            publish_stride_gauges(marks)
    except Exception:
        note_counter_error("session_lcp")


def note_prefix(engine, position):
    """Remember this prompt boundary when a resume switch is on and KV matches it.

    An odd prompt is stored at the even token before it. The copied ring still
    holds that odd token; resuming there writes the slot again.
    """
    if not marks_enabled():
        return
    from .fidelity import note_counter_error

    try:
        if getattr(engine, "pending", None) is not None:
            return
        if int(position) != int(engine.position) or engine.position <= 0:
            return
        aligned = align_keep(engine.position)
        if aligned <= 0:
            return
        rings = _capture_mark_rings(engine)
        marks = getattr(engine, "_prefix_marks", None)
        if marks is None:
            marks = PrefixMarks()
            engine._prefix_marks = marks
        marks.add(aligned, rings)
    except Exception:
        note_counter_error("session_lcp")


def rollback(engine, keep):
    """Roll KV back to ``keep`` or the nearest earlier position the ring allows.

    Returns the number of KV tokens still valid. ``0`` means the caller resets.
    A pending token is dropped, not flushed: it is past the common prefix.
    """
    engine._usable()
    if getattr(engine, "pending", None) is not None:
        engine.pending = None
    drive = engine.drive
    geometry = _geometry(drive)
    if geometry is None:
        return 0
    window, ring = geometry
    marks = getattr(engine, "_prefix_marks", None)
    positions = () if marks is None else marks.positions()
    target, how = choose_resume(engine.position, keep, window, ring, positions)
    if target <= 0:
        return 0
    try:
        # A rewind restores rings and moves the drive. Finish a CQ1 wait, an
        # engram future, and a pager write first. A full reset drains again.
        trace = getattr(engine, "trace", None)
        drain = getattr(trace, "drain_inflight", None)
        if callable(drain):
            drain()
        if how == "mark":
            saved = marks.rings_for(target)
            if saved is None:
                return 0
            restore_rings(drive, saved)
        _rewind(drive, target)
        engine.position = target
        engine.prediction = None
        # Off leaves the prompt-end list alone. On, copies past the resume are
        # the discarded timeline. A stride copy is what the resume counter sees.
        if stride_tokens() > 0 and marks is not None:
            if how == "mark" and marks.is_stride(target):
                engine._stride_resumes = int(getattr(engine, "_stride_resumes", 0) or 0) + 1
            marks.drop_after(target)
            publish_stride_gauges(marks)
    except Exception:
        engine.poisoned = True
        raise
    return target
