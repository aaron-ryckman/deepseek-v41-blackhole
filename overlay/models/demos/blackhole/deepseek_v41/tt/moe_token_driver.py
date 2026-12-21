# SPDX-License-Identifier: Apache-2.0
"""Opt-in prepared A/read/admit/B token replay.

Prepare only after captures are verified, then retain every serving instance and
its allocation lifetime until close. Every subsequent backend slot write must go
through ResidencyTransactions.mutate, including rollback. Direct set_slots,
external trace execution, allocation/free and concurrent runner calls invalidate
this contract. Native admission reads the published physical slot map, never the
pager's logical cache. A failed transaction permanently poisons its layer.
"""

from threading import Lock


def physical_ids(backend):
    """Validate the backend physical map, including expert ownership."""
    if backend._poisoned:
        raise RuntimeError("backend residency poisoned")
    result = []
    for owner, slots in enumerate(backend.residency):
        for expert in slots:
            if expert is None:
                continue
            expert = int(expert)
            if not 0 <= expert < 384 or expert // 96 != owner or expert in result:
                raise RuntimeError("invalid physical expert mapping")
            result.append(expert)
    return result


class ResidencyTransactions:
    """Share one instance with the prepared runner and background pager.

    Native mutate acquires the per-layer admission mutex with the GIL released.
    The callback owns that mutex across page DMA and completion; publication is
    after callback success. Other layers may page concurrently. Never call
    mutate recursively, or hold a backend lock while entering it.
    """

    def __init__(self, backends, *, native_module=None):
        if not backends or any(int(layer) < 0 for layer in backends):
            raise ValueError("nonempty nonnegative layer mapping required")
        if native_module is None:
            import ttnn

            native_module = ttnn._ttnn.tensor
        self.backends = dict(backends)
        self._drivers = 0
        self.closed = False
        for backend in self.backends.values():
            with backend._lock:
                if getattr(backend, "_native_residency_owner", None) is not None:
                    raise RuntimeError("backend already attached to native residency")
        self.native_module = native_module
        self.native = native_module.NativeMoEResidency(max(self.backends) + 1)
        attached = []
        try:
            for layer, backend in self.backends.items():
                with backend._lock:
                    if getattr(backend, "_native_residency_owner", None) is not None:
                        raise RuntimeError("backend already attached to native residency")
                    backend._native_residency_owner = self
                    attached.append(backend)
                self.mutate(layer, lambda: None)
        except BaseException:
            for backend in attached:
                with backend._lock:
                    backend._native_residency_owner = None
            raise

    def mutate(self, layer, write):
        if self.closed:
            raise RuntimeError("native residency closed")
        backend = self.backends[layer]

        def transaction():
            with backend._lock:
                if backend._native_residency_owner is not self:
                    raise RuntimeError("native residency ownership changed")
                backend._native_residency_transaction = self
                try:
                    write()
                    return physical_ids(backend)
                finally:
                    backend._native_residency_transaction = None

        return self.native.mutate(layer, transaction)

    def close(self):
        if self._drivers:
            raise RuntimeError("close prepared programs before detaching residency")
        for backend in self.backends.values():
            with backend._lock:
                if getattr(backend, "_native_residency_owner", None) is self:
                    backend._native_residency_owner = None
        self.closed = True

    def is_protected(self, layer):
        return self.native.is_protected(layer)

    def poison(self, layer):
        self.native.poison(layer)


class PreparedTokenDriver:
    """A bounded prepared token program; repeated layers reuse captures.

    Exactly one six-expert token row is supported per step.
    Hit steps run entirely in C++. Python executes only explicit host callbacks
    and a demand callback after a physical miss. Demand callbacks must return
    after ResidencyTransactions has published all required pages.
    """

    def __init__(self, servings, *, residency=None, demand=None, native_module=None, host_callbacks=None):
        self.servings = tuple(servings)
        if not self.servings:
            raise ValueError("at least one captured layer required")
        backends = {}
        for serving in self.servings:
            layer = serving.backend.layer_id
            if layer in backends and backends[layer] is not serving.backend:
                raise ValueError("a layer cannot refer to different backends")
            if not serving.verified or len(serving.traces) != 2:
                raise RuntimeError("capture and verify both phases before preparation")
            if getattr(serving.backend, "rows", 1) != 1:
                raise ValueError("prepared token driver supports one token row")
            serving.verify()
            backends[layer] = serving.backend
        self._owns_residency = residency is None
        self.residency = residency or ResidencyTransactions(backends, native_module=native_module)
        for layer, backend in backends.items():
            if self.residency.backends.get(layer) is not backend:
                raise ValueError("shared residency backend mismatch")
        try:
            self.native = self.residency.native_module.NativeMoETokenRunner(self.residency.native)
            host_callbacks = host_callbacks or {}
            if any(index < 0 or index > len(self.servings) for index in host_callbacks):
                raise ValueError("host callback position outside prepared token")
            for index, serving in enumerate(self.servings):
                if index in host_callbacks:
                    self.native.append_callback(host_callbacks[index])
                layer = serving.backend.layer_id

                def miss(picks, layer=layer, backend=serving.backend):
                    if demand is None:
                        resident = physical_ids(backend)
                        missing = sorted(set(map(int, picks)) - set(resident))
                        raise RuntimeError(
                            f"physical residency miss before expert replay: layer={layer} "
                            f"picks={list(picks)} physical={resident} missing={missing}"
                        )
                    demand(layer, picks)

                self.native.append(
                    layer,
                    serving.backend.mesh,
                    *serving.traces,
                    serving.route_shard,
                    serving.host_picks,
                    serving.backend.rows * 6,
                    miss,
                )
            if len(self.servings) in host_callbacks:
                self.native.append_callback(host_callbacks[len(self.servings)])
        except BaseException:
            if self._owns_residency:
                self.residency.close()
            raise
        self._lifecycle = Lock()
        self.residency._drivers += 1
        self.closed = False

    def append_callback(self, callback):
        if self.closed:
            raise RuntimeError("prepared runner closed")
        self.native.append_callback(callback)

    def run(self, *, pipeline_b=False):
        if self.closed:
            raise RuntimeError("prepared runner closed")
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("prepared runner already running")
        try:
            if self.closed:
                raise RuntimeError("prepared runner closed")
            self.native.run(pipeline_b=pipeline_b)
            return tuple(serving.output for serving in self.servings)
        finally:
            self._lifecycle.release()

    def close(self):
        # Trace lifetime belongs to the serving instances. Dropping the prepared
        # native program first prevents replay after they release their traces.
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("cannot close running prepared program")
        try:
            if not self.closed:
                self.closed = True
                self.native = None
                self.residency._drivers -= 1
                if self._owns_residency:
                    self.residency.close()
        finally:
            self._lifecycle.release()
