# SPDX-License-Identifier: Apache-2.0
"""Start the Engram lookup on the last Markov iteration, and keep it only when it is the verify list.

The hash cache is prefix-stable: a later hash of a longer list overwrites the prefix the early hash
wrote. A shorter or shifted list restores every early slot the new hash will not cover, then hashes
the final list. One prefetch batch is in flight. A redraft drains that batch and submits the full list.
"""

from __future__ import annotations

import os

SWITCH = "QWEN38_DS41_ENGRAM_HASH_LAST"
_BUDGET = dict(
    lookup_pipe=1,
    engram_lookup_ms=0.0,
    engram_lookup_wait_ms=0.0,
    engram_write_ms=0.0,
    engram_ms=0.0,
)


class _Early:
    def __init__(self, key, snapshot, owner):
        self.key = key
        self.snapshot = snapshot
        self.owner = owner


def enabled():
    return os.environ.get(SWITCH) == "1"


def _piped(plan):
    return bool(getattr(plan, "lookup_pipe", False) and getattr(plan, "engram_deadlines", False))


def notify_last_markov(owner, result):
    """Call the wave hook with this wave's ids. No hook leaves the draft unchanged."""
    hook = getattr(owner, "_engram_hash_last", None)
    if hook is not None:
        hook(list(result))


def hash_last_hook(plan, prefix, position):
    """Hook for one draft wave. None keeps the Markov loop on the default path."""
    if not enabled() or plan is None or not _piped(plan):
        return None
    prefix = tuple(int(token) for token in prefix)
    position = int(position)

    def hook(wave, prefix=prefix, position=position, plan=plan):
        offer(plan, (*prefix, *wave), position)

    return hook


def _drive(plan):
    return getattr(plan, "drive", None)


def _pending(plan):
    drive = _drive(plan)
    if drive is None:
        return None
    return getattr(drive, "_early_engram", None)


def _cache(plan, *, ensure=False):
    drive = _drive(plan)
    if drive is None:
        return None
    state = getattr(drive, "hash_state", None)
    if state is None and ensure:
        prepare = getattr(drive, "ensure_hash_state", None)
        if prepare is not None:
            prepare()
            state = getattr(drive, "hash_state", None)
    if state is None:
        return None
    return getattr(state, "cache", None)


def _snapshot(cache, position, length):
    if cache is None or position < 0 or length < 1 or position + length > cache.shape[1]:
        return None
    return cache[0, position : position + length].detach().clone()


def _restore_uncovered(cache, snapshot, old_pos, new_pos, new_len):
    """Put back early-hash slots the next hash will not overwrite."""
    if cache is None or snapshot is None:
        return
    old_len = int(snapshot.shape[0])
    for offset in range(old_len):
        slot = old_pos + offset
        if new_len and new_pos <= slot < new_pos + new_len:
            continue
        cache[0, slot] = snapshot[offset]


def _preimage(cache, old, old_pos, new_pos, new_len):
    """Cache slice as it was before any early hash in this chain."""
    if cache is None or new_pos < 0 or new_len < 1 or new_pos + new_len > cache.shape[1]:
        return None
    image = cache[0, new_pos : new_pos + new_len].detach().clone()
    if old is None:
        return image
    old_len = int(old.shape[0])
    for offset in range(new_len):
        slot = new_pos + offset
        old_offset = slot - old_pos
        if 0 <= old_offset < old_len:
            image[offset] = old[old_offset]
    return image


def _close(pending):
    owner = pending.owner
    drain = getattr(owner, "drain_layer_lookup", None)
    if drain is not None:
        drain()


def _arm_budget(plan):
    budget = getattr(plan, "budget", None)
    if isinstance(budget, dict):
        budget.update(_BUDGET)
    else:
        plan.budget = dict(_BUDGET)


def offer(plan, tokens, position):
    """Submit one lookup for this wave, or replace the in-flight one when the list grew."""
    if not enabled() or not _piped(plan):
        return
    tokens = tuple(int(token) for token in tokens)
    position = int(position)
    if not tokens:
        return
    key = (position, tokens)
    drive = _drive(plan)
    if drive is None:
        return
    pending = getattr(drive, "_early_engram", None)
    if pending is not None and pending.key == key:
        return
    cache = _cache(plan, ensure=True)
    old = None
    if pending is not None:
        _close(pending)
        if cache is not None:
            _restore_uncovered(cache, pending.snapshot, pending.key[0], position, len(tokens))
        from .fidelity import note_engram_hash_resubmit

        note_engram_hash_resubmit()
        old = pending
        drive._early_engram = None
    if old is None:
        snapshot = _snapshot(cache, position, len(tokens))
    elif cache is None:
        snapshot = None
    else:
        snapshot = _preimage(cache, old.snapshot, old.key[0], position, len(tokens))
    if snapshot is None:
        # No replacement hash will cover the overlap, so the early write has to come back out.
        if old is not None and cache is not None:
            _restore_uncovered(cache, old.snapshot, old.key[0], 0, 0)
        return
    drive._early_engram = _Early(key, snapshot, plan)
    try:
        plan._submit_lookup(list(tokens), position)
    except BaseException:
        drive._early_engram = None
        drain = getattr(plan, "drain_layer_lookup", None)
        if drain is not None:
            drain()
        _restore_uncovered(cache, snapshot, position, 0, 0)
        raise


def reuse_early_lookup(plan, tokens, position):
    """True when ``prepare_host`` should keep the in-flight lookup.

    A different list drains it, restores the hash-cache tail, and returns False so the caller
    submits the verify list. The lookup may have started on another row width; the batch moves
    onto this plan because every width shares one prefetch.
    """
    pending = _pending(plan)
    if pending is None:
        return False
    tokens = tuple(int(token) for token in tokens)
    position = int(position)
    key = (position, tokens)
    drive = _drive(plan)
    if enabled() and pending.key == key and _piped(plan):
        if pending.owner is not plan:
            plan._layer_lookup = getattr(pending.owner, "_layer_lookup", None)
            pending.owner._layer_lookup = None
        drive._early_engram = None
        _arm_budget(plan)
        from .fidelity import note_engram_hash_reuse

        note_engram_hash_reuse()
        return True
    _close(pending)
    cache = _cache(plan, ensure=False)
    if cache is not None:
        _restore_uncovered(cache, pending.snapshot, pending.key[0], position, len(tokens))
    if drive is not None:
        drive._early_engram = None
    if pending.key != key:
        from .fidelity import note_engram_hash_resubmit

        note_engram_hash_resubmit()
    return False


def cancel_early_lookup(plan):
    """Drop an early lookup the verify pass will not consume, and undo its hash-cache write."""
    pending = _pending(plan)
    if pending is None:
        return
    _close(pending)
    cache = _cache(plan, ensure=False)
    if cache is not None:
        _restore_uncovered(cache, pending.snapshot, pending.key[0], 0, 0)
    drive = _drive(plan)
    if drive is not None:
        drive._early_engram = None
