# SPDX-License-Identifier: Apache-2.0
"""Accepted-count buffer the next device draft reads.

Verify still decides acceptance on the host, including the DSML grammar. The
decision's consumed count and last token are copied into a four-int buffer.
The next draft reads that buffer for its seed instead of waiting on a fresh
host argument, and its input writes are queued at the end of verify so they
overlap the host stretch before the next trace.

What this removes: that stretch's stall in front of the draft input writes
(commit mask, seed row, geometry, phases). The prediction readback, the draft
trace, the candidate read, and the Markov chain stay on the host. Acceptance
does not move: the buffer stores the host's decision.

What it does not do: a calls block that is open, or that this pass's tokens
open, does not publish. The next draft then takes the host seed, and the
verify-time grammar check still rejects an illegal structural draft.
"""

from __future__ import annotations

from types import SimpleNamespace

from .fidelity import COUNTERS, env_on, stats_enabled

SWITCH = "QWEN38_DS41_DRAFT_DEVICE_HANDOFF"
VALID, CONSUMED, TOKEN, POSITION = 0, 1, 2, 3

_logged = False


def enabled():
    """True only when ``QWEN38_DS41_DRAFT_DEVICE_HANDOFF`` is ``1``."""
    return env_on(SWITCH)


def log_once():
    """One line per process, and only when the switch is on."""
    global _logged
    if _logged or not enabled():
        return
    _logged = True
    print('{"event": "draft_device_handoff"}', flush=True)


def calls_block_open(sampler):
    """True while a DSML calls block is open or a structural position is active.

    No sampler, or a sampler with no grammar, is free. A value position inside
    the block counts: the block is open, so the host check stays in charge.
    """
    grammar = getattr(sampler, "dsml", None) if sampler is not None else None
    if grammar is None:
        return False
    if getattr(grammar, "in_block", False):
        return True
    constraining = getattr(grammar, "constraining", None)
    return bool(constraining()) if callable(constraining) else False


def block_open_after(sampler, tokens):
    """True when publishing would skip a host check the next pass still needs.

    The session feeds the grammar after decode returns. This clones it and
    feeds the same tokens so a block this pass opens is not published into.
    A feed that fails is also a host-path case: the grammar, not the buffer,
    has to see that token.
    """
    if calls_block_open(sampler):
        return True
    grammar = getattr(sampler, "dsml", None) if sampler is not None else None
    if grammar is None or not tokens:
        return False
    piece = getattr(sampler, "_piece", None)
    if piece is None:
        return True
    clone = grammar.clone()
    for token in tokens:
        if not clone.feed(piece(token)):
            return True
        if getattr(clone, "in_block", False):
            return True
        constraining = getattr(clone, "constraining", None)
        if callable(constraining) and constraining():
            return True
    return False


def note_pass():
    """One decode pass whose next draft read the device buffer."""
    if stats_enabled() and enabled():
        COUNTERS.add(draft_handoff_passes=1)


def note_fallback():
    """One decode pass that stayed on the host path because a calls block was open."""
    if stats_enabled() and enabled():
        COUNTERS.add(draft_handoff_fallbacks=1)


class HandoffBuffer:
    """Four ints. Slot 0 is 1 when a draft may read the other three.

    The device tensor, when a plan allocates one, is a copy of these ints.
    Tests use the slots directly. ``invalidate`` clears the flag the host
    reads; it does not zero a tensor the in-flight trace still has to read.
    """

    def __init__(self):
        self.slots = [0, 0, 0, 0]

    def publish(self, consumed, last_token, position):
        if type(consumed) is not int or consumed < 1:
            raise ValueError("handoff consumed count must be a positive int")
        if type(last_token) is not int or last_token < 0:
            raise ValueError("handoff token must be a non-negative int")
        if type(position) is not int or position < 0:
            raise ValueError("handoff position must be a non-negative int")
        self.slots[:] = [1, consumed, last_token, position]

    def peek(self):
        if self.slots[VALID] != 1:
            return None
        return SimpleNamespace(
            consumed=self.slots[CONSUMED],
            last_token=self.slots[TOKEN],
            position=self.slots[POSITION],
        )

    def invalidate(self):
        self.slots[VALID] = 0


def prepare_pass(sampler, buffer):
    """How this decode pass may use a record the previous pass published.

    ``off`` is the inert path. ``fallback`` is an open calls block: the record
    is dropped and the counter moves. ``empty`` means the switch is on and
    there is nothing to read yet. ``use`` means the next draft reads the buffer.
    """
    if not enabled():
        return "off"
    log_once()
    if calls_block_open(sampler):
        buffer.invalidate()
        note_fallback()
        return "fallback"
    if buffer.peek() is None:
        return "empty"
    note_pass()
    return "use"


def resolve_run(host_seed, host_position, record, prewritten, mode):
    """The seed this draft runs, and whether the queued input writes are still valid.

    ``prewritten`` is ``(seed, position)`` or None. Off and empty always rewrite.
    Use and fallback keep a preload only when the token and the position are the
    ones this run would write. A redraft is empty, so it rewrites.
    """
    host_seed = int(host_seed)
    if mode == "use" and record is not None:
        seed = int(record.last_token)
    else:
        seed = host_seed
    # When disabled or empty, rewrite the draft inputs instead of keeping a preload.
    # Fallback keeps one only when it is the same token and position the host
    # would have written, so an open calls block does not rebuild the same DMA.
    if mode not in ("use", "fallback") or prewritten is None:
        return seed, False
    got_seed, got_pos = prewritten
    if int(got_seed) == seed and int(got_pos) == int(host_position):
        return seed, True
    return seed, False


def trace_reads_buffer(source, dest, copy):
    """First op of a draft trace: read the accepted-count buffer.

    Without a buffer the trace uses the original host input.
    ``copy`` is ``ttnn.copy`` on device and a fake in tests.
    """
    if source is None or dest is None:
        return False
    copy(source, dest)
    return True


def take_handoff(device, seed, position):
    """Consume this pass's mode. Return ``(seed, keep_preload, record)``.

    The first draft that sees ``use`` reads the buffer once and clears the
    flag. A redraft in the same pass then sees ``empty`` and takes the host seed.
    """
    mode = getattr(device, "handoff_mode", "off")
    record = None
    if mode == "use":
        record = device.handoff.peek()
        device.handoff.invalidate()
        device.handoff_mode = "empty"
    chosen, keep = resolve_run(seed, position, record, getattr(device, "_prewritten", None), mode)
    return chosen, keep, record


def begin_draft(device, sampler):
    """Set ``device.handoff_mode`` for the draft that is about to run.

    A host drafter, or the switch off, leaves the mode ``off`` and does not
    touch the counters. The mode is consumed by the first ``run`` so a redraft
    in the same pass takes the host path.
    """
    if device is None:
        return "off"
    if not enabled() or not hasattr(device, "handoff"):
        if hasattr(device, "handoff_mode"):
            device.handoff_mode = "off"
        return "off"
    mode = prepare_pass(sampler, device.handoff)
    device.handoff_mode = mode
    return mode


def arm_next_draft(device, sampler, output, consumed, last_token, verify_position, next_position, table, freqs, noise):
    """Publish the host's decision and queue the next draft's input writes.

    Returns ``off``, ``skip``, ``published``, or ``preloaded``. ``skip`` is an
    open calls block: nothing is queued, and a stale preload is dropped.
    ``published`` stores the record when the trace or the embedding table is
    not ready to write yet. The next ``run`` still reads the record.
    """
    if device is None or not enabled():
        return "off"
    log_once()
    if block_open_after(sampler, output):
        device.clear_handoff()
        return "skip"
    device.handoff.publish(int(consumed), int(last_token), int(verify_position))
    if table is None or freqs is None or noise is None or getattr(device, "trace", None) is None:
        return "published"
    device.preload_handoff(int(last_token), int(next_position), table, freqs, noise)
    return "preloaded"
