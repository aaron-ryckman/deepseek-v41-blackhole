# SPDX-License-Identifier: Apache-2.0
"""One timed host read of short per-layer rows.

The decode step already waits once, when it reads every layer's route ids.
A second feature that only needs a few numbers per layer should join that
wait instead of synchronizing on its own.

Router-ahead expert IDs share this transfer with a 128-dimensional projection.
The dtypes differ (bfloat16 and uint16), so the device packs
them by bitcast, not by a numeric cast, and the host reads that one buffer.
``read_together`` is the unpinned path: each batch still has its own reader,
and every ``on_wait`` sees the same wall time.

The packed read splits that one wait by payload words. Both elements are two
bytes, so the word counts are the byte share. The shares sum to the wait.
A channel that is off gets none of it. A channel that is alone gets all of it.

CPU tests stash rows and never touch a device. A bound ``reader`` is the
device path: it returns the whole buffer once.
"""

from __future__ import annotations

from time import perf_counter


class LayerBatch:
    """Host view of ``layers`` rows of ``width`` values.

    ``stash`` stands in for a device slot write. ``bind`` installs the one
    device read. ``pull`` returns every row, from the reader when one is bound.
    """

    def __init__(self, layers, width, *, fill=0, on_wait=None):
        count = int(layers)
        wide = int(width)
        if count < 1 or wide < 1:
            raise ValueError("layer batch needs a positive shape")
        self.layers = count
        self.width = wide
        self.on_wait = on_wait
        self._fill = fill
        self._rows = [[fill] * wide for _ in range(count)]
        self._reader = None

    def stash(self, layer, row):
        """Replace one host row. The device reader ignores stashed rows."""
        index = int(layer)
        if index < 0 or index >= self.layers:
            raise IndexError(index)
        values = list(row)
        if len(values) != self.width:
            raise ValueError("row width differs")
        self._rows[index] = values

    def bind(self, reader):
        """``reader()`` returns the whole buffer, once per token."""
        if reader is not None and not callable(reader):
            raise TypeError("layer batch reader must be callable")
        self._reader = reader

    def pull(self):
        if self._reader is None:
            return [list(row) for row in self._rows]
        raw = self._reader()
        if raw is None:
            return [list(row) for row in self._rows]
        return rows_from_values(raw, self.layers, self.width)


def rows_from_values(raw, layers, width):
    """Split a host buffer into ``layers`` rows of ``width``.

    Accepts a torch tensor, a flat sequence, or a list of rows. A short
    buffer raises: a shape change on the device should not look like a
    sentinel row.
    """
    if hasattr(raw, "detach"):
        raw = raw.detach()
    if hasattr(raw, "reshape"):
        flat = list(raw.reshape(-1).tolist())
    else:
        flat = list(raw)
        if flat and isinstance(flat[0], (list, tuple)):
            if len(flat) != layers or any(len(row) != width for row in flat):
                raise ValueError("layer batch shape differs")
            return [list(row) for row in flat]
    need = layers * width
    if len(flat) < need:
        raise ValueError("layer batch is short")
    return [list(flat[index * width : (index + 1) * width]) for index in range(layers)]


def split_side_wait(elapsed, hidden_words, router_words):
    """Split one packed read's wait across the two payloads.

    ``hidden_words`` and ``router_words`` are uint16 elements. The hidden
    share is ``elapsed * hidden / total``; the router share is the rest, so
    the two add back to ``elapsed``. A zero elapsed, or a side with no words,
    gives that side nothing.
    """
    elapsed = float(elapsed)
    hidden_words = int(hidden_words)
    router_words = int(router_words)
    total = hidden_words + router_words
    if elapsed <= 0.0 or total <= 0:
        return 0.0, 0.0
    hidden_ms = elapsed * (hidden_words / total)
    return hidden_ms, elapsed - hidden_ms


def flat_words(raw):
    """Integer elements of a host buffer, masked to 16 bits."""
    if hasattr(raw, "detach"):
        raw = raw.detach()
    if hasattr(raw, "reshape"):
        values = list(raw.reshape(-1).tolist())
    else:
        values = list(raw)
        if values and isinstance(values[0], (list, tuple)):
            flat = []
            for row in values:
                flat.extend(row)
            values = flat
    return [int(value) & 0xFFFF for value in values]


def bf16_words_to_array(words, layers, width):
    """Rebuild float32 values from bfloat16 bits stored in uint16 words."""
    import numpy as np

    bits = np.asarray(words, dtype=np.int64).reshape(int(layers), int(width)) & 0xFFFF
    return np.ascontiguousarray((bits.astype(np.uint32) << 16).view(np.float32))


def float_to_bf16_words(values):
    """Top 16 bits of each float32. Inverse of ``bf16_words_to_array`` for exact bf16 values."""
    import numpy as np

    array = np.asarray(values, dtype=np.float32).reshape(-1)
    return (array.view(np.uint32) >> 16).astype(np.uint16)


def router_rows_from_words(words, layers, rows, width=6):
    """Row 0 of each layer, matching the router reader's ``[:, 0, :]`` slice."""
    import numpy as np

    array = np.asarray(words, dtype=np.int64).reshape(int(layers), int(rows), int(width))
    return array[:, 0, :].tolist()


def read_together(batches):
    """Pull every batch once and return ``(rows_per_batch, wait_ms)``.

    The wait is the wall time of the copies, not a second device sync. Each
    batch's ``on_wait`` sees that same wall time, so two features sharing the
    section can each record it. An empty list returns no rows and a zero wait.
    """
    if not batches:
        return [], 0.0
    started = perf_counter()
    rows = [batch.pull() for batch in batches]
    elapsed = (perf_counter() - started) * 1000.0
    for batch in batches:
        callback = batch.on_wait
        if callback is not None:
            callback(elapsed)
    return rows, elapsed
