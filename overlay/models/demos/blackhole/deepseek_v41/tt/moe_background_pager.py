# SPDX-License-Identifier: Apache-2.0
"""Priority background paging. Only the worker mutates physical slot mappings.

The pacing owner must clear protection before waiting for demand admission and
protect current AND next before submitting compute. Protection changes serialize
with the entire write/publication transaction. Native runners must also pass the
shared NativeMoEResidency object so native admissions use the same exclusion.
"""

from collections import OrderedDict
from concurrent.futures import Future
from threading import Condition, Thread
from time import perf_counter


class BoundedPageSource:
    """Byte-bounded immutable hot LRU over a file-backed (layer, expert) reader."""

    def __init__(self, reader, max_bytes=0):
        if max_bytes < 0:
            raise ValueError("negative hot budget")
        self.reader, self.max_bytes = reader, max_bytes
        self.hot, self.retained_bytes = OrderedDict(), 0

    def __call__(self, layer, expert):
        key = (layer, expert)
        if key in self.hot:
            self.hot.move_to_end(key)
            return self.hot[key].copy()
        pages = {name: bytes(value) for name, value in self.reader(layer, expert).items()}
        size = sum(map(len, pages.values()))
        if size <= self.max_bytes:
            while self.retained_bytes + size > self.max_bytes:
                _, old = self.hot.popitem(last=False)
                self.retained_bytes -= sum(map(len, old.values()))
            self.hot[key] = pages
            self.retained_bytes += size
        return pages.copy()


class PredictionExpired(RuntimeError):
    """A queued advisory request expired before its worker reservation."""


class BackgroundPager:
    def __init__(self, backends, source, *, native_state=None, publication_hooks=None):
        for backend in backends.values():
            owner = getattr(backend, "_native_residency_owner", None)
            if owner is not None and native_state is not owner:
                raise ValueError("attached backends require their ResidencyTransactions wrapper")
        self.backends, self.source, self.native_state = backends, source, native_state
        self.publication_hooks = dict(publication_hooks or {})
        self.cv = Condition()
        self.pending, self.protected, self.required = {}, set(), {}
        self.clock, self.age = 0, {}
        self.closed, self.failure = False, None
        self.active = set()
        self.started = set()
        self.stats = dict(
            demand_writes=0,
            background_writes=0,
            deduplicated=0,
            write_seconds=0.0,
            resident_demand_hits=0,
            inflight_demand_waits=0,
            prefetch_promotions=0,
            expired_not_started=0,
        )
        self.worker = Thread(target=self._run, name="moe-pager-cq1", daemon=True)
        self.worker.start()

    def set_protected(self, current=None, next_layer=None):
        started = perf_counter()
        with self.cv:
            self.protected = {x for x in (current, next_layer) if x is not None}
            self.cv.notify_all()
            self.cv.wait_for(lambda: not self.active.intersection(self.protected))
        return (perf_counter() - started) * 1000

    def request(self, layer, expert, *, demand=False):
        if layer not in self.backends or not isinstance(expert, int) or not 0 <= expert < 384:
            raise ValueError("invalid layer or expert")
        with self.cv:
            if self.failure:
                raise RuntimeError("pager poisoned") from self.failure
            if self.closed:
                raise RuntimeError("pager closed")
            key = layer, expert
            self.clock += 1
            self.age[key] = self.clock
            if key in self.pending:
                item = self.pending[key]
                if demand:
                    self.stats["inflight_demand_waits"] += 1
                    if not item[1]:
                        self.stats["prefetch_promotions"] += 1
                item[1] |= demand  # promote queued predictions to true misses
                self.stats["deduplicated"] += 1
                self.cv.notify_all()
                return item[0]
            future = Future()
            if any(expert in owner for owner in self.backends[layer].residency):
                self.stats["resident_demand_hits"] += int(demand)
                future.set_result(False)
            else:
                self.pending[key] = [future, demand, self.clock]
                self.cv.notify_all()
            return future

    def prefetch(self, layer, experts):
        return [self.request(layer, int(e)) for e in dict.fromkeys(experts)]

    def expire_prediction(self, layer, expert, expected_future):
        """Cancel only the exact unstarted, unpromoted advisory request."""
        key = layer, expert
        with self.cv:
            item = self.pending.get(key)
            if item is None or item[0] is not expected_future or item[1] or key in self.started or item[0].done():
                return False
            del self.pending[key]
            self.stats["expired_not_started"] += 1
            expected_future.set_exception(PredictionExpired("queued prediction expired before start"))
            self.cv.notify_all()
            return True

    def ensure_resident(self, layer, experts):
        ids = set(map(int, experts))
        capacity = [len(owner) for owner in self.backends[layer].residency]
        if any(sum(e // 96 == die for e in ids) > capacity[die] for die in range(4)):
            raise ValueError("required picks exceed owner capacity")
        started = perf_counter()
        with self.cv:
            if layer in self.protected:
                raise RuntimeError("clear layer protection before admission")
            self.cv.wait_for(lambda: layer not in self.active or self.failure is not None)
            self.required[layer] = ids
            self.cv.notify_all()
        futures = [self.request(layer, e, demand=True) for e in sorted(ids)]
        misses = sum(bool(f.result()) for f in futures)
        with self.cv:
            if not all(any(e in owner for owner in self.backends[layer].residency) for e in ids):
                raise RuntimeError("physical residency changed during admission")
        return misses, (perf_counter() - started) * 1000

    def _run(self):
        while True:
            with self.cv:
                eligible = []
                while not self.closed and not eligible:
                    eligible = [
                        k
                        for k in self.pending
                        if k[0] not in self.protected
                        and any(
                            e not in self.required.get(k[0], set()) for e in self.backends[k[0]].residency[k[1] // 96]
                        )
                        and (self.native_state is None or not self.native_state.is_protected(k[0]))
                    ]
                    if not eligible:
                        self.cv.wait(timeout=0.001)
                if self.closed:
                    return
                key = min(eligible, key=lambda k: (not self.pending[k][1], self.pending[k][2]))
                future, _, _ = self.pending[key]
                self.started.add(key)  # reserve before source IO, not only DMA
            try:
                pages = self.source(*key)  # IO outside pacing lock; recheck priority afterwards
                with self.cv:
                    if self.closed:
                        return
                    if key[0] in self.protected:
                        continue
                    if not self.pending[key][1] and any(
                        v[1] and k[0] not in self.protected for k, v in self.pending.items()
                    ):
                        continue
                    layer, expert = key
                    backend = self.backends[layer]
                    owner = expert // 96
                    slots = backend.residency[owner]
                    victims = [i for i, e in enumerate(slots) if e not in self.required.get(layer, set())]
                    if not victims:
                        continue
                    slot = min(victims, key=lambda i: -1 if slots[i] is None else self.age.get((layer, slots[i]), 0))

                    self.active.add(layer)

                def transaction():
                    backend.set_slots([(owner, slot, expert, pages)], publish_membership=False, cq_id=1)
                    hook = self.publication_hooks.get(layer)
                    if hook is not None:
                        try:
                            hook(backend, cq_id=1)
                        except BaseException:
                            backend._poisoned = True
                            raise
                    return [int(e) for ids in backend.residency for e in ids if e is not None]

                start = perf_counter()
                try:
                    if self.native_state is None:
                        transaction()
                    else:
                        self.native_state.mutate(layer, transaction)
                    with self.cv:
                        self.stats["write_seconds"] += perf_counter() - start
                        self.stats["demand_writes" if self.pending[key][1] else "background_writes"] += 1
                        del self.pending[key]
                        if not future.done():
                            future.set_result(True)
                finally:
                    with self.cv:
                        self.active.discard(layer)
                        self.cv.notify_all()
            except RuntimeError as error:
                if self.native_state is not None and str(error) == "native layer protected":
                    continue
                self._fail(error)
                return
            except BaseException as error:
                self._fail(error)
                return
            finally:
                with self.cv:
                    self.started.discard(key)
                    self.cv.notify_all()

    def _fail(self, error):
        with self.cv:
            self.failure = error
            for item in self.pending.values():
                if not item[0].done():
                    item[0].set_exception(error)
            self.pending.clear()
            self.closed = True

    def close(self):
        with self.cv:
            self.closed = True
            for future, _, _ in self.pending.values():
                if not future.done():
                    future.set_exception(RuntimeError("pager closed"))
            self.cv.notify_all()
        self.worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
