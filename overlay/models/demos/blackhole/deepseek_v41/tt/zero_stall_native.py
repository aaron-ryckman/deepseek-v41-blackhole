"""Native ordered causal trace dispatch; only source preparation crosses to Python."""

import os
from threading import Lock
from time import perf_counter

from .fidelity import env_on, note_prompt_write_early

KIND = "zero-causal-segments"


def native_zero_capabilities(native_module=None):
    if native_module is None:
        import ttnn

        native_module = ttnn._ttnn.tensor
    runner = getattr(native_module, "NativeMoETokenRunner", None)
    append = hasattr(runner, "append_trace")
    available = append and all(
        hasattr(runner, key)
        for key in ("append_callback", "run", "last_trace_replays", "last_trace_completions", "last_trace_wall_ns")
    )
    return dict(available=available, runner_kind=KIND, append_trace=append)


class NativeZeroPlan:
    """Own a compiled callback/trace sequence without physical admission attachment."""

    def __init__(self, plan, *, num_command_queues, native_module=None, verify=None):
        if num_command_queues != 2:
            raise ValueError("Native zero replay requires two command queues")
        if native_module is None:
            import ttnn

            native_module = ttnn._ttnn.tensor
        self.capabilities = native_zero_capabilities(native_module)
        if not self.capabilities["available"]:
            raise RuntimeError("Native zero replay requires compiled append_trace and completion counters")
        self.plan, self.pager = plan, plan.pager
        self.closed = self.poisoned = False
        self.native = self.state = None
        self._lifecycle = Lock()
        self._verify = verify or self.verify
        self.ticket = None
        self.specs = plan.native_segment_specs()
        if not self.specs or len(self.specs) != len(plan.traces):
            raise ValueError("Native zero program must cover every captured causal segment")
        # Layer 0 replays from Python so Engram lookup overlaps it. The runner starts at the next segment.
        self.early = bool(getattr(plan, "engram_early", False))
        self.native_from = 1 if self.early else 0
        # One reservation, then every segment replay queued back to back. The host gaps are the
        # per-segment finish and callback, not data. Publication waits until the pass ends.
        self.fuse = (
            os.environ.get("QWEN38_DS41_SEGMENT_FUSE") == "1"
            and not self.early
            and getattr(plan, "cards", None) is not None
            and not getattr(plan, "prefill", False)
        )
        if self.fuse and not getattr(plan.drive, "_segment_fuse_logged", False):
            print('{"event": "segment_fuse", "segments": %d}' % len(self.specs), flush=True)
            plan.drive._segment_fuse_logged = True
        try:
            # This state owns only the native program mutex. ZeroStallPager owns
            # physical slots; no NativeMoEResidency is attached to a backend.
            self.state = native_module.NativeMoEResidency(1)
            self.native = native_module.NativeMoETokenRunner(self.state)
            for index, spec in enumerate(self.specs[self.native_from :], self.native_from):
                self.native.append_callback(lambda index=index: self.before_segment(index))
                self.native.append_trace(plan.drive.mesh, spec["trace"], cq_id=0)
            self.native.append_callback(lambda: self.before_segment(len(self.specs)))
            self.native_count = len(self.specs) - self.native_from
        except BaseException:
            self.native = self.state = None
            raise
        plan.drive._native_zero_plan = self

    def verify(self):
        from .live_native import NativeLivePlan

        NativeLivePlan.verify(self)

    def before_segment(self, index):
        # Completions count only traces this runner launched. An early layer 0 is outside it.
        if self.native.last_trace_completions != index - self.native_from:
            raise RuntimeError("Native segment completion was not observed before its callback")
        prompt = getattr(self.plan.drive, "_prompt_attribution", None)
        if prompt is not None:
            prompt.native_completed(self, index)
        rolling = self.pager.publication_mode == "rolling"
        if getattr(self.pager, "order_gap", False) and index:
            # The previous trace has completed, so this queue is idle. Queue packed writes now.
            self.pager.flush_ordered_writes(reopen=True)
        if index:
            if rolling:
                # A wide pass holds the body out of publication until its last group.
                # Width 32 always takes the original call.
                if getattr(self, "_prompt_replay_hold", False):
                    self.pager.complete_segment(self.ticket, release_bodies=False)
                else:
                    self.pager.complete_segment(self.ticket)
                self.ticket = None
        if index == len(self.specs):
            if getattr(self.plan, "_prompt_finish", None) is not None:
                self.plan.prompt_finish_completed()
            return
        if index:
            sources = getattr(self.plan, "segment_source", None)
            source_index = (index - 1) if sources is None else sources[index]
            if source_index is not None:
                self.host_ms += self.plan.prepare_source_group(source_index)
        if rolling:
            spec = self.specs[index]
            started = perf_counter()
            # The first group snapshots the body. A later group of the same token
            # re-locks that snapshot; reserve_segment would refuse the second copy.
            if getattr(self, "_prompt_replay_relock", False):
                self.ticket = self.pager.relock_segment(spec["touched"], body_layers=spec["bodies"])
            else:
                self.ticket = self.pager.reserve_segment(spec["touched"], body_layers=spec["bodies"])
            self.reservation_ms += (perf_counter() - started) * 1000
        if getattr(self.pager, "order_gap", False):
            self.pager.fence_ordered(self.specs[index]["touched"])
        if getattr(self.pager, "spare_gap", False):
            # Previous pass's map event. Reserve waited out that publication.
            self.pager.fence_spare()
        if index == len(self.specs) - 1 and getattr(self.plan, "_prompt_finish", None) is not None:
            self.plan.prompt_finish_ready()
        if prompt is not None:
            prompt.native_ready(self, index)

    def _armed_prompt_row(self):
        """The row plan when this replay should run several 32-row encoder groups."""
        plan = self.plan
        row = getattr(plan, "plan", None)
        if row is None:
            row = plan
        if not getattr(row, "_prompt_groups_armed", False):
            return None
        if int(getattr(row, "prompt_trace_groups", 1) or 1) <= 1:
            return None
        return row

    def _run_prompt_groups(self):
        """One captured encoder trace per staged group. ``None`` means a single run.

        The caller still checks the single-run counters. Each group is checked
        here, because ``run`` resets those counters.
        """
        row = self._armed_prompt_row()
        if row is None:
            self.native.run(pipeline_b=False)
            return None
        # Expert-major MoE replaces the per-group segment replay. Width 32 and
        # the switch off leave ``_expert_major_armed`` false and take the loop below.
        replay = getattr(row, "expert_major_replay", None)
        if getattr(row, "_expert_major_armed", False) and callable(replay):
            return replay()
        per = self.native_count
        walls = []
        callbacks = hits = misses = 0
        groups = int(row.prompt_trace_groups)
        # One pager token covers every group. end_token_rows checks all of the
        # concatenated rows against the one map reserve_segment recorded.
        # Publishing a body after its first group would move that map before the
        # next group runs it, so the body stays ineligible until the last group.
        self._prompt_replay_hold = False
        self._prompt_replay_relock = False
        try:
            for group in range(groups):
                self._prompt_replay_relock = group > 0
                self._prompt_replay_hold = group + 1 < groups
                row.install_prompt_group(group)
                self.native.run(pipeline_b=False)
                row.stash_prompt_routes(group)
                piece = list(self.native.last_trace_wall_ns)
                if (
                    self.native.last_trace_replays != per
                    or self.native.last_trace_completions != per
                    or self.native.last_host_callbacks != per + 1
                    or self.native.last_miss_callbacks != 0
                    or self.native.last_hits != 0
                    or len(piece) != per
                    or any(type(value) is not int or value < 0 for value in piece)
                ):
                    raise RuntimeError("Native zero dispatch counters differ from the prepared causal program")
                walls.extend(piece)
                callbacks += self.native.last_host_callbacks
                hits += self.native.last_hits
                misses += self.native.last_miss_callbacks
        finally:
            self._prompt_replay_hold = False
            self._prompt_replay_relock = False
        row.apply_prompt_lengths()
        return (per * groups, walls, callbacks, hits, misses)

    def replay_live(self, stream):
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("Native zero program already running")
        try:
            if self.closed or self.poisoned:
                raise RuntimeError("Native zero program closed or poisoned")
            self._verify()
            self.host_ms = self.reservation_ms = 0.0
            self.ticket = None
            boundary = self.plan.begin_live(stream)
            # The region write already releases the GIL. The pager's Python does not,
            # so keep new writes off draft, prepare, and finish. The fused wait is
            # the window: this thread is idle inside the device sync.
            gap = getattr(self.pager, "replay_gap", False)
            ordered = getattr(self.pager, "order_gap", False)
            spare = getattr(self.pager, "spare_gap", False)
            # Prompt only. finish_live queues the next landing-slot write while the
            # hold is up, so that DMA starts in front of the next pass's first trace
            # and overruns it. Leave the hold down after this replay so the write
            # overlaps finish and the next preamble. Decode and ordered packing stay
            # held. The next begin_token reserves the published map, not the landing
            # bytes, and hold_writes does not abort a write already in flight.
            release_early = (
                gap
                and not ordered
                and not self.fuse
                and getattr(self.plan, "prefill", False)
                and env_on("QWEN38_DS41_PROMPT_WRITE_EARLY")
            )
            if gap:
                self.pager.hold_writes(True)
                self.plan.budget["pager_gap"] = 1
                if ordered:
                    self.plan.budget["pager_order"] = 1
                if spare:
                    self.plan.budget["pager_spare"] = 1
            try:
                if self.fuse:
                    walls, elapsed_ms = self._replay_fused()
                    count = len(self.specs)
                    host_callbacks = hits = misses = 0
                else:
                    early_ns = self._replay_early() if self.early else 0
                    if ordered:
                        self.pager.open_ordered_prepare()
                    elif gap:
                        self.pager.hold_writes(False)
                    started = perf_counter()
                    try:
                        grouped = self._run_prompt_groups()
                    finally:
                        if ordered:
                            self.pager.flush_ordered_writes()
                        elif gap:
                            self.pager.hold_writes(True)
                    stopped = perf_counter()
                    elapsed_ms = (stopped - started) * 1000
                    prompt = getattr(self.plan.drive, "_prompt_attribution", None)
                    if prompt is not None:
                        prompt.native_window(self, started, stopped)
                    if grouped is None:
                        count = self.native_count
                        walls = list(self.native.last_trace_wall_ns)
                        if (
                            self.native.last_trace_replays != count
                            or self.native.last_trace_completions != count
                            or self.native.last_host_callbacks != count + 1
                            or self.native.last_miss_callbacks != 0
                            or self.native.last_hits != 0
                            or len(walls) != count
                            or any(type(value) is not int or value < 0 for value in walls)
                        ):
                            raise RuntimeError("Native zero dispatch counters differ from the prepared causal program")
                        if self.early:
                            walls = [early_ns, *walls]
                        host_callbacks = self.native.last_host_callbacks
                        hits = self.native.last_hits
                        misses = self.native.last_miss_callbacks
                    else:
                        count, walls, host_callbacks, hits, misses = grouped
            finally:
                # Stay held through finish and the next pass's draft and prepare,
                # unless this prompt pass is releasing the landing-slot write early.
                if release_early:
                    self.pager.hold_writes(False)
                    note_prompt_write_early()
                elif gap:
                    self.pager.hold_writes(True)
            output, stats = self.plan.finish_live(
                boundary=boundary,
                host_ms=self.host_ms,
                dispatch_ms=max(0.0, elapsed_ms - self.host_ms),
                segment_completion_ms=sum(walls) / 1e6,
                reservation_ms=self.reservation_ms,
                already_completed=True,
            )
            stats.update(
                native_runner=True,
                native_runner_kind=KIND,
                native_trace_replays=count,
                native_trace_completions=count,
                native_host_callbacks=host_callbacks,
                native_hits=hits,
                native_miss_callbacks=misses,
                native_trace_wall_ns=walls,
                native_zero_runner=dict(self.capabilities),
            )
            return output, stats
        except BaseException as error:
            self.poisoned = True
            if getattr(self.plan, "_prompt_finish", None) is not None:
                self.plan.abort_prompt_finish()
            self.pager.abort_token(error)
            if getattr(self.plan, "engram_deadlines", False):
                try:
                    self.plan.drain_layer_lookup()
                except BaseException:
                    pass
            raise
        finally:
            self._lifecycle.release()

    def _replay_fused(self):
        """Queue every causal segment, then wait once. Cards already hold the source rows."""
        import ttnn

        specs = self.specs
        rolling = self.pager.publication_mode == "rolling"
        if rolling:
            touched = sorted({layer for spec in specs for layer in spec["touched"]})
            bodies = sorted({layer for spec in specs for layer in spec["bodies"]})
            started = perf_counter()
            self.ticket = self.pager.reserve_segment(touched, body_layers=bodies)
            self.reservation_ms += (perf_counter() - started) * 1000
        mesh = self.plan.mesh
        launched = False
        trace_event = None
        attribution = getattr(self.plan.drive, "_device_attribution", None)
        started = perf_counter()
        deadlines = bool(getattr(self.plan, "engram_deadlines", False))
        push_at = self.plan.engram_segment if getattr(self.plan, "engram_push", False) else None
        ready = getattr(self.plan, "_engram_ready", None) if push_at else None
        lookup_pipe = bool(getattr(self.plan, "lookup_pipe", False)) and push_at is not None
        try:
            if getattr(self.pager, "spare_gap", False):
                # One map event for every layer. Reserve waited out the publication that recorded it.
                self.pager.fence_spare()
            for index, spec in enumerate(specs):
                if getattr(self.pager, "order_gap", False):
                    self.pager.fence_ordered(spec["touched"])
                if deadlines:
                    layer = self.plan.engram_segments.get(index)
                    if layer is not None:
                        self.plan.upload_engram_deadline(layer)
                if not deadlines and lookup_pipe and index == 0:
                    # Layer 0 does not read Engram rows. Gather while that trace runs.
                    if attribution is None:
                        ttnn.execute_trace(mesh, spec["trace"], cq_id=0, blocking=False)
                    else:
                        attribution.execute_trace(ttnn, mesh, spec["trace"], cq_id=0, blocking=False)
                    launched = True
                    ready = self.plan._join_lookup()
                    continue
                if not deadlines and push_at is not None and index == push_at:
                    if ready is None:
                        raise RuntimeError("Engram rows were not ready to push")
                    # Segment 0 is already running. It does not read these rows.
                    write_started = perf_counter()
                    self.plan._upload_engram(ready, 1)
                    self.plan._engram_ready = None
                    ready = None
                    uploaded = ttnn.record_event(mesh, 1)
                    ttnn.wait_for_event(0, uploaded)
                    self.plan._cq1_armed = False
                    write_ms = (perf_counter() - write_started) * 1000
                    self.plan.budget["engram_write_ms"] = write_ms
                    self.plan.budget["engram_ms"] = self.plan.budget.get("engram_lookup_ms", 0.0) + write_ms
                if attribution is None:
                    ttnn.execute_trace(mesh, spec["trace"], cq_id=0, blocking=False)
                else:
                    attribution.execute_trace(ttnn, mesh, spec["trace"], cq_id=0, blocking=False)
                launched = True
            trace_event = ttnn.record_event(mesh, 0)
        finally:
            # Writes run only while this thread sits in the device wait.
            # Ordered mode packs bytes there and queues the card write after the wait, so this
            # pass cannot read a buffer the pager is still filling.
            open_writes = getattr(self.pager, "replay_gap", False) and (trace_event is not None or launched)
            ordered = open_writes and getattr(self.pager, "order_gap", False)
            if ordered:
                self.pager.open_ordered_prepare()
            elif open_writes:
                self.pager.hold_writes(False)
            try:
                if trace_event is not None:
                    ttnn.event_synchronize(trace_event)
                elif launched:
                    ttnn.synchronize_device(mesh, cq_id=0)
            finally:
                if ordered:
                    self.pager.flush_ordered_writes()
                elif open_writes:
                    self.pager.hold_writes(True)
                if deadlines:
                    import sys

                    propagating = sys.exc_info()[0] is not None
                    try:
                        # A failed upload may have submitted CQ1 bytes without its
                        # ordering event. Drain them before dropping input owners.
                        if propagating:
                            ttnn.synchronize_device(mesh, cq_id=1)
                    finally:
                        try:
                            self.plan.drain_layer_lookup()
                        except BaseException:
                            if not propagating:
                                raise
        stopped = perf_counter()
        elapsed_ms = (stopped - started) * 1000
        if attribution is not None:
            attribution.fused(self.plan, specs, started, stopped)
        if rolling and self.ticket is not None:
            self.pager.complete_segment(self.ticket)
            self.ticket = None
        self.plan.budget["segment_fuse"] = 1
        self.plan.budget["fuse_ms"] = elapsed_ms
        return [int(elapsed_ms * 1_000_000)], elapsed_ms

    def _replay_early(self):
        """Replay the pre-Engram segment while its rows upload on queue 1.

        The trace does not read those rows. Queue 0 waits for the upload only after this
        trace has finished, and before the runner launches the Engram segment.
        """
        import ttnn

        pending = self.plan._engram_pending
        if pending is None:
            raise RuntimeError("Engram rows were not deferred for the early segment")
        tokens, position = pending
        self.plan._engram_pending = None
        spec = self.specs[0]
        if self.pager.publication_mode == "rolling":
            started = perf_counter()
            self.ticket = self.pager.reserve_segment(spec["touched"], body_layers=spec["bodies"])
            self.reservation_ms += (perf_counter() - started) * 1000
        if getattr(self.pager, "order_gap", False):
            self.pager.fence_ordered(spec["touched"])
        trace_event = None
        launched = False
        trace_started = perf_counter()
        if getattr(self.pager, "spare_gap", False):
            self.pager.fence_spare()
        window = trace_started
        try:
            prompt = getattr(self.plan.drive, "_prompt_attribution", None)
            if prompt is not None:
                prompt.native_ready(self, 0)
            ttnn.execute_trace(self.plan.mesh, spec["trace"], cq_id=0, blocking=False)
            launched = True
            trace_event = ttnn.record_event(self.plan.mesh, 0)
            window = perf_counter()
            self.plan.prepare_engram(tokens, position, cq_id=1)
        finally:
            self.plan.budget["early_engram_ms"] = (perf_counter() - window) * 1000
            if trace_event is not None:
                ttnn.event_synchronize(trace_event)
            elif launched:
                ttnn.synchronize_device(self.plan.mesh, cq_id=0)
        self.plan._join_cq1()
        early_ms = (perf_counter() - trace_started) * 1000
        self.plan.budget["early_trace_ms"] = early_ms
        self.plan.budget["engram_early"] = 1
        return int(early_ms * 1_000_000)

    def read_token(self):
        return self.plan.read_token()

    def close(self):
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("Cannot close a running native zero program")
        try:
            if not self.closed:
                self.native = self.state = None
                if getattr(self.plan.drive, "_native_zero_plan", None) is self:
                    self.plan.drive._native_zero_plan = None
                self.plan.close()
                self.closed = True
        finally:
            self._lifecycle.release()
