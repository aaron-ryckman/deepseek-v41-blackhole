# SPDX-License-Identifier: Apache-2.0
"""Bounded CPU preparation owned by one row pass; no device work on workers."""

from time import perf_counter


class LayerLookup:
    """Hold one prefetch batch open until all consumer deadlines have passed.

    Hashing runs on the existing single preparation worker. The prefetch pool owns
    its two readers; returning a layer never joins another layer's reader. Closing
    drains every reader before another batch can use the pool, including on errors.
    """

    def __init__(self, executor, prefetch, build_ids):
        self._batch = None
        self._closed = False
        self._started = perf_counter()

        def start():
            manager = prefetch.batch(build_ids())
            return manager, manager.__enter__()

        self._job = executor.submit(start)

    def result(self, layer):
        if self._closed:
            raise RuntimeError("Engram lookup already closed")
        started = perf_counter()
        if self._batch is None:
            self._batch = self._job.result()
        rows, work_ms, _ = self._batch[1].result(layer)
        return rows, work_ms, (perf_counter() - started) * 1000

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._batch is None:
            self._batch = self._job.result()
        self._batch[0].__exit__(None, None, None)
        return (perf_counter() - self._started) * 1000


class PromptInputs:
    """Two host epochs: the current uploads and one bounded preparation future.

    Retries keep the following epoch. Every replacement/error drains its worker;
    all device copies remain on the caller, after the preceding replay completed.
    The caller owns the executor and shuts it down after closing these epochs.
    """

    def __init__(self, executor):
        self.executor = executor
        self.current = self.pending = self.key = None

    def stage(self, key, build):
        if self.pending is not None:
            if self.key == key:
                return
            self._drain()
        self.key = key
        self.pending = self.executor.submit(build)

    def prepare(self, key, build):
        self.current = None
        started = perf_counter()
        hit = self.pending is not None and self.key == key
        if hit:
            pending, self.pending, self.key = self.pending, None, None
            self.current = pending.result()
        else:
            if self.pending is not None:
                # Await before a retry can open another Engram prefetch batch.
                # Lookup and preparation share the same serial executor.
                if self.key[0] > key[0]:
                    self.pending.result()
                else:
                    self._drain()
            self.current = build()
        return self.current, hit, (perf_counter() - started) * 1000

    def _drain(self):
        pending, self.pending, self.key = self.pending, None, None
        if pending is not None:
            pending.result()

    def close(self):
        self.current = None
        self._drain()


class BoundedHostCache:
    """LRU bounded by charged payload bytes and entry count; values are immutable."""

    def __init__(self, limit, *, max_entries=1024):
        from collections import OrderedDict

        self.limit, self.max_entries = limit, max_entries
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = self.evictions = 0

    def get(self, key, size, build):
        if key in self.entries:
            value, charged = self.entries.pop(key)
            self.entries[key] = value, charged
            self.hits += 1
            return value
        self.misses += 1
        if size > self.limit:
            return build()
        while self.entries and (self.bytes + size > self.limit or len(self.entries) >= self.max_entries):
            _, (_, charged) = self.entries.popitem(last=False)
            self.bytes -= charged
            self.evictions += 1
        value = build()
        self.entries[key] = value, size
        self.bytes += size
        return value
