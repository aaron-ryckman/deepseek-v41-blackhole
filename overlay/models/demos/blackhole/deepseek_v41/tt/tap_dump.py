# SPDX-License-Identifier: Apache-2.0
"""Prefill tap dump. Default off.

When ``QWEN38_DS41_TAP_DUMP`` is a non-empty directory, a full prefill pass
keeps the concatenated mean HC streams for layers 37-39 (the tensor the device
draft path builds before ``absorb``) and this module writes the committed rows
plus their token ids. Decode and encoder passes do not write. An empty or unset
variable adds no device op and no file.
"""

from __future__ import annotations

import os
from threading import Lock

import numpy as np

from .fidelity import (
    COUNTERS,
    stats_enabled,
    tap_dump_byte_budget,
    tap_dump_enabled,
)

SWITCH = "QWEN38_DS41_TAP_DUMP"
BYTES = "QWEN38_DS41_TAP_DUMP_BYTES"


class _Writer:
    """One process, one directory. Request indexes follow ``prefill()`` calls."""

    def __init__(self):
        self.lock = Lock()
        self.request = -1
        self.sequence = 0
        self.used = 0

    def reset(self):
        with self.lock:
            self.request = -1
            self.sequence = 0
            self.used = 0

    def note_request(self):
        if not tap_dump_enabled():
            return
        with self.lock:
            self.request += 1

    def write(self, plan, position, consumed, tokens):
        if not tap_dump_enabled():
            return None
        consumed = int(consumed)
        position = int(position)
        if consumed < 1:
            raise ValueError("tap dump consumed count must be positive")
        if len(tokens) < consumed:
            raise ValueError("tap dump token list is shorter than the committed rows")
        store = getattr(plan, "store", None)
        buffer = None if store is None else store.get("tap_dump")
        if buffer is None:
            raise RuntimeError("tap dump is on but this prefill trace did not keep the tap means")
        rows = _committed_rows(plan.read(buffer), consumed)
        token_ids = np.asarray([int(token) for token in tokens[:consumed]], dtype=np.int32)
        positions = np.arange(position, position + consumed, dtype=np.int32)
        taps = np.ascontiguousarray(rows, dtype=np.float16)
        payload = int(token_ids.nbytes + positions.nbytes + taps.nbytes)
        directory = os.environ.get(SWITCH, "").strip()
        with self.lock:
            request = self.request if self.request >= 0 else 0
            if self.used + payload > tap_dump_byte_budget():
                _note(passes=1, budget_stops=1)
                return None
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"tap-{self.sequence:06d}.npz")
            temporary = path + ".tmp"
            with open(temporary, "wb") as handle:
                np.savez_compressed(
                    handle,
                    tokens=token_ids,
                    positions=positions,
                    taps=taps,
                    request=np.asarray(request, dtype=np.int32),
                )
            os.replace(temporary, path)
            self.sequence += 1
            self.used += payload
        _note(tokens=consumed, nbytes=payload, passes=1)
        return path


WRITER = _Writer()


def reset_state():
    """Test hook. The served process never calls this."""
    WRITER.reset()


def note_prefill_request():
    """Count one host prefill. No-op while the switch is off."""
    WRITER.note_request()


def remember_tokens(plan, tokens, *, encoder=False):
    """Host-side token ids for the pass that is about to replay. No-op while off."""
    if encoder or not getattr(plan, "prefill", False) or not tap_dump_enabled():
        return
    plan._tap_dump_tokens = [int(token) for token in tokens]


def should_stash(plan):
    """True only for a full prefill segment that has all three tap means."""
    if not tap_dump_enabled() or not getattr(plan, "prefill", False):
        return False
    if getattr(plan, "device_draft", None) is None:
        return False
    return len(getattr(plan, "tap_means", ()) or ()) == 3


def stash_prefill_taps(plan):
    """Keep the draft path's concatenated tap means. No device op while off.

    Called from the captured full-prefill segment, before ``absorb`` clears
    ``tap_means``. Layers 37-39 are prefixed in that same segment, so the three
    means are live device tensors. Replay writes the kept buffer; the host
    reads it after the pass.
    """
    if not should_stash(plan):
        return None
    import ttnn

    return plan.keep("tap_dump", ttnn.concat(list(plan.tap_means), dim=-1))


def observe_prefill_pass(plan, position, consumed):
    """``LiveDecodeTrace`` observer. Encoder passes never call this."""
    if not tap_dump_enabled():
        return None
    tokens = getattr(plan, "_tap_dump_tokens", None)
    if tokens is None:
        raise RuntimeError("tap dump is on but this prefill pass has no token ids")
    return WRITER.write(plan, position, consumed, tokens)


def install_prefill_observer(trace):
    """Point one trace at the dump. Leaves the observer unset while off."""
    if not tap_dump_enabled():
        return
    trace.prompt_pass_observer = observe_prefill_pass


def _note(*, tokens=0, nbytes=0, passes=0, budget_stops=0):
    if not stats_enabled() or not tap_dump_enabled():
        return
    fields = {}
    if tokens:
        fields["prefill_tap_tokens"] = int(tokens)
    if nbytes:
        fields["prefill_tap_bytes"] = int(nbytes)
    if passes:
        fields["prefill_tap_passes"] = int(passes)
    if budget_stops:
        fields["prefill_tap_budget_stops"] = int(budget_stops)
    if fields:
        COUNTERS.add(**fields)


def _committed_rows(value, consumed):
    if hasattr(value, "detach"):
        value = value.detach().to(dtype=_float32()).cpu().numpy()
    array = np.asarray(value)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"tap dump expected rows by width, got shape {tuple(array.shape)}")
    if array.shape[0] < consumed:
        raise ValueError("tap dump buffer is shorter than the committed rows")
    return array[:consumed]


def _float32():
    import torch

    return torch.float32
