"""Native A/read/admit/B replay with current-token host state and CQ1 paging.

Token calls are serialized by LiveDecodeTrace. Eviction domains are per layer;
observing all actual routes after a completed token precedes every subsequent
layer admission, without adding a Python hit callback to each native layer.
"""

from time import perf_counter
from types import SimpleNamespace


def observe_token_routes(pager, routes):
    """Commit actual hit recency under the pager's transaction pacing lock."""
    with pager.cv:
        # A demand future may wake its caller just before the worker clears
        # its active transaction marker in finally. Wait for that retirement.
        pager.cv.wait_for(lambda: not pager.active or pager.failure is not None)
        if pager.failure is not None:
            raise RuntimeError("pager poisoned") from pager.failure
        if pager.closed:
            raise RuntimeError("pager closed")
        if pager.active or pager.pending:
            raise RuntimeError("bulk observation requires completed demand transactions")
        ids = {layer: set(map(int, picks)) for layer, picks in routes.items()}
        for layer, required in ids.items():
            resident = {e for owner in pager.backends[layer].residency for e in owner if e is not None}
            if not required.issubset(resident):
                raise RuntimeError("physical residency changed before route observation")
        for layer, required in ids.items():
            pager.required[layer] = required
            # One coherent router row has one recency bucket, including ties.
            pager.clock += 1
            for expert in required:
                pager.age[layer, expert] = pager.clock
        pager.cv.notify_all()


class NativeLivePlan:
    """Own the native driver/worker before releasing the underlying captures."""

    def __init__(self, plan, *, num_command_queues):
        if num_command_queues != 2:
            raise ValueError("Native live replay requires two command queues")
        if any(
            hasattr(stage["block"].ffn.backend, "_zero_inactive_slots")
            or getattr(stage["block"].ffn.backend, "_poisoned", False)
            for stage in plan.stages
        ):
            raise ValueError("Native live replay refuses inactive or poisoned expert slots")
        import torch
        import ttnn
        from .moe_background_pager import BackgroundPager
        from .moe_token_driver import PreparedTokenDriver, ResidencyTransactions

        self.plan = plan
        self.closed = self.poisoned = False
        self.runner = self.pager = self.residency = None
        self.host_state_ms = self.paging_ms = 0.0
        self.misses = 0
        self.views = []
        backends = {stage["layer"]: stage["block"].ffn.backend for stage in plan.stages}
        try:
            policies = {
                (getattr(backend, "transfer", "cq"), getattr(backend, "table_publication", "ttnn"))
                for backend in backends.values()
            }
            if len(policies) != 1 or any(
                getattr(backend, "dma_pinned_buffers", None) is not None for backend in backends.values()
            ):
                raise ValueError("Live paging requires one unrestricted transfer policy on all layers")
            self.expert_transfer, self.table_publication = next(iter(policies))
            requested = (
                getattr(plan.drive, "expert_transfer", self.expert_transfer),
                getattr(plan.drive, "table_publication", self.table_publication),
            )
            if requested != (self.expert_transfer, self.table_publication):
                raise ValueError("Resolved backend transfer differs from the live drive policy")
            self.residency = ResidencyTransactions(backends)
            self.pager = BackgroundPager(
                backends,
                lambda layer, expert: plan.stages[layer]["block"].ffn.pager.loader(expert),
                native_state=self.residency,
                publication_hooks={
                    layer: lambda backend, cq_id: backend.refresh_membership(cq_id=cq_id) for layer in backends
                },
            )
            for layer, backend in backends.items():
                old = plan.stages[layer]["block"].ffn.pager
                for expert, age in old._age.items():
                    self.pager.age[layer, expert] = age
                self.pager.clock = max(self.pager.clock, old._clock)
                self.pager.required[layer] = set(getattr(old, "_required", set()))
            callbacks = {}
            for index, stage in enumerate(plan.stages):
                backend = stage["block"].ffn.backend
                picks = stage["route_buffers"]["_picks"]
                view = SimpleNamespace(
                    backend=backend,
                    verified=True,
                    traces=(stage["a_trace"], stage["b_trace"]),
                    route_shard=ttnn.get_device_tensors(picks)[0],
                    host_picks=ttnn.from_torch(
                        torch.full(tuple(picks.shape), 65535, dtype=torch.int32),
                        dtype=ttnn.uint16,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                    ),
                    output=stage["output"],
                    verify=self.verify,
                )
                self.views.append(view)
                callbacks[index] = lambda index=index: self.before_layer(index)
            callbacks[len(plan.stages)] = self.finish_head
            self.runner = PreparedTokenDriver(
                self.views, residency=self.residency, demand=self.demand, host_callbacks=callbacks
            )
            plan.drive._native_live_plan = self
        except BaseException:
            self.close()
            raise

    def verify(self):
        import ttnn
        from ttnn.unsafe_allocation_tracker import UnsafeAllocationTracker

        get_unsafe = ttnn._ttnn.operations.trace.get_unsafe_tracked_ids
        if any(get_unsafe(self.plan.drive.mesh, trace) for trace in self.plan.traces):
            ttnn.synchronize_device(self.plan.drive.mesh)
            for trace in self.plan.traces:
                UnsafeAllocationTracker(self.plan.drive.mesh).verify_before_replay(trace)
            if any(get_unsafe(self.plan.drive.mesh, trace) for trace in self.plan.traces):
                raise RuntimeError("device allocation appeared during native live verification")

    def before_layer(self, index):
        import ttnn

        stage = self.plan.stages[index]
        previous = self.plan.stages[index - 1] if index else None
        self.plan.copy_inputs(
            stage,
            previous["output"] if previous else self.stream,
            previous["ffn_pre"] if previous else self.plan.drive.model.initial_pre,
        )
        attention = stage["block"].attention
        if stage["source"]:
            ttnn.execute_trace(self.plan.drive.mesh, stage["p_trace"], cq_id=0, blocking=False)
        if stage["compressed_live"]:
            started = perf_counter()
            attention.prepare_live_state(
                stage["attn_x"] if stage["source"] else None, stage["projection"][0] if stage["source"] else None
            )
            self.host_state_ms += (perf_counter() - started) * 1000

    def finish_head(self):
        import ttnn

        last = self.plan.stages[-1]
        self.plan.copy_head(last["output"], last["ffn_pre"])
        ttnn.execute_trace(self.plan.drive.mesh, self.plan.head_trace, cq_id=0, blocking=True)

    def demand(self, layer, picks):
        misses, elapsed = self.pager.ensure_resident(layer, picks)
        self.misses += misses
        self.paging_ms += elapsed
        # NativeMoETokenRunner reacquires the admission mutex and checks the
        # published physical map before B; CQ1 membership is published first.

    def replay_live(self, stream):
        if self.closed or self.poisoned:
            raise RuntimeError("native live plan closed or poisoned")
        try:
            from .dma_safety import summarize_transfer_info

            self.verify()
            self.stream = stream
            self.host_state_ms = self.paging_ms = 0.0
            self.misses = 0
            self.runner.run(pipeline_b=False)
            routes = {view.backend.layer_id: view.host_picks.to_torch().reshape(-1).tolist() for view in self.views}
            observe_token_routes(self.pager, routes)
            for stage, view in zip(self.plan.stages, self.views):
                stage["block"].ffn.last_picks = view.host_picks.to_torch().reshape(1, 6).long()
            return self.plan.output, dict(
                paging_ms=self.paging_ms,
                host_state_ms=self.host_state_ms,
                misses=self.misses,
                traces=len(self.plan.traces),
                native_runner=True,
                native_hits=self.runner.native.last_hits,
                native_miss_callbacks=self.runner.native.last_miss_callbacks,
                expert_transfer=getattr(self, "expert_transfer", "cq"),
                table_publication=getattr(self, "table_publication", "ttnn"),
                transfer_info={
                    getattr(view.backend, "layer_id", index): summarize_transfer_info(
                        getattr(view.backend, "last_transfer_info", None)
                    )
                    for index, view in enumerate(self.views)
                },
                native_host_callbacks=self.runner.native.last_host_callbacks,
            )
        except BaseException:
            self.poisoned = True
            raise

    def close(self):
        if self.closed:
            return
        if self.runner is not None:
            self.runner.close()
            self.runner = None
        # Serving verification callbacks bind this owner. Break both retained
        # view paths so releasing a plan promptly frees its persistent buffers.
        self.views.clear()
        if self.pager is not None:
            self.pager.close()
        if self.residency is not None:
            self.residency.close()
        # The original synchronous pagers remain reusable after detachment.
        if self.pager is not None:
            for stage in self.plan.stages:
                layer, ffn = stage["layer"], stage["block"].ffn
                with ffn.pager._lock:
                    ffn.pager.residency = [list(owner) for owner in ffn.backend.residency]
                    ffn.pager._age = {
                        expert: self.pager.age.get((layer, expert), 0)
                        for owner in ffn.backend.residency
                        for expert in owner
                        if expert is not None
                    }
                    ffn.pager._clock = self.pager.clock
                    ffn.pager._required = set(self.pager.required.get(layer, set()))
        self.closed = True
        if getattr(getattr(self.plan, "drive", None), "_native_live_plan", None) is self:
            self.plan.drive._native_live_plan = None
        self.plan.close()
