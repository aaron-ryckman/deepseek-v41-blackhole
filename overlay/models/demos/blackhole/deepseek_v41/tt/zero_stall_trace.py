"""Resident-only grouped traces with current-token compression boundaries."""

import time
from functools import lru_cache


def partition_sources(stages):
    """Each source starts a group; preceding window layers need no host stop."""
    groups = []
    for stage in stages:
        if not groups or stage["source"]:
            groups.append([])
        groups[-1].append(stage)
    if not groups:
        raise ValueError("Zero-stall trace requires backbone layers")
    return groups


def replay_groups(groups, *, initial_trace, execute, prepare, finish):
    """One initial segment, then one segment per actual host source boundary."""
    host_ms = dispatch_ms = 0.0
    started = time.perf_counter()
    execute(initial_trace)
    dispatch_ms += (time.perf_counter() - started) * 1000
    for group in groups:
        # The previous segment already projected this source from the preceding
        # current-token device output. Non-source metadata needs no own readback.
        started = time.perf_counter()
        for stage in group:
            if stage["compressed_live"]:
                prepare(stage)
        host_ms += (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        execute(group[0]["body_trace"])
        dispatch_ms += (time.perf_counter() - started) * 1000
    return finish(host_ms, dispatch_ms)


def execute_reserved_segment(pager, touched, bodies, execute, fence):
    """Keep every touched layer protected until an actual foreground completion."""
    started = time.perf_counter()
    ticket = pager.reserve_segment(touched, body_layers=bodies)
    reserved_ms = (time.perf_counter() - started) * 1000
    execute()
    started = time.perf_counter()
    fence()
    completion_ms = (time.perf_counter() - started) * 1000
    pager.complete_segment(ticket)
    return reserved_ms, completion_ms


def validate_routes(selected, true, backends, *, residencies=None):
    if len(selected) != len(backends) or len(true) != len(backends):
        raise ValueError("Incomplete batched router readback")
    substitutions = 0
    maps = [backend.residency for backend in backends] if residencies is None else residencies
    if len(maps) != len(backends):
        raise ValueError("Incomplete router residency versions")
    for picks, original, mapping in zip(selected, true, maps):
        for row in (picks, original):
            if len(row) != 6 or len(set(row)) != 6 or any(type(x) is not int or not 0 <= x < 384 for x in row):
                raise ValueError("Invalid batched router picks")
        resident = {x for owner in mapping for x in owner if x is not None}
        if not set(picks).issubset(resident):
            raise RuntimeError("Resident-only router selected an inactive expert")
        substitutions += len(set(original) - set(picks))
    return substitutions


def resident_stand_ins(picks, mapping):
    """For the pager's books: each pick the full bank lacks becomes a spare resident expert."""
    resident = {x for owner in mapping for x in owner if x is not None}
    spare = iter(sorted(resident - set(picks)))
    return [expert if expert in resident else next(spare) for expert in picks]


@lru_cache(maxsize=128)
def _resident_book(mapping):
    """Immutable membership keyed by map contents, including old token snapshots."""
    return frozenset(expert for owner in mapping for expert in owner if expert is not None)


@lru_cache(maxsize=128)
def _resident_order(resident):
    """Sort only when a missing pick actually needs a spare."""
    return tuple(sorted(resident))


def resident_rows(rows, mapping, *, cache=False):
    """Stand-ins for every row of one layer. The resident set does not depend on the row.

    Most rows are already resident, so the spare sort runs only when a pick is missing.
    """
    resident = (
        _resident_book(tuple(tuple(owner) for owner in mapping))
        if cache
        else {x for owner in mapping for x in owner if x is not None}
    )
    fixed = []
    ordered = None
    for picks in rows:
        if all(expert in resident for expert in picks):
            fixed.append(list(picks))
            continue
        if cache:
            try:
                if ordered is None:
                    ordered = _resident_order(resident)
            except TypeError:
                # Excluding an original pick may leave sortable spares even
                # when the whole bank has no total order.
                spare = iter(sorted(resident - set(picks)))
            else:
                original = set(picks)
                # Skip all original picks, including resident picks later in the row.
                # The generator examines no more of the ordered bank than needed.
                spare = (expert for expert in ordered if expert not in original)
        else:
            spare = iter(sorted(resident - set(picks)))
        fixed.append([expert if expert in resident else next(spare) for expert in picks])
    return fixed


def prepare_residency(maps):
    """Build route-independent tables from this token's reserved maps."""
    result = []
    for mapping in maps:
        resident = frozenset(expert for owner in mapping for expert in owner if expert is not None)
        result.append((resident, tuple(sorted(resident))))
    return tuple(result)


def resident_rows_prepared(rows, table):
    """Preserve the original sorted-spare order without sorting for each row."""
    resident, ordered = table
    fixed = []
    for picks in rows:
        if all(expert in resident for expert in picks):
            fixed.append(list(picks))
            continue
        picked = set(picks)
        spare = (expert for expert in ordered if expert not in picked)
        fixed.append([expert if expert in resident else next(spare) for expert in picks])
    return fixed


def route_faults_prepared(picks, tables):
    """Report the same layer/row/expert order against prepared resident sets."""
    faults = []
    for layer, (rows, table) in enumerate(zip(picks, tables)):
        resident = table[0]
        for row, chosen in enumerate(rows):
            faults.extend((layer, row, expert) for expert in chosen if expert not in resident)
    return faults


def route_faults(picks, maps):
    """(layer, row, expert) for each pick a token's map does not hold. ``picks`` is [layer][row][six]."""
    faults = []
    for layer, (rows, mapping) in enumerate(zip(picks, maps)):
        resident = {expert for owner in mapping for expert in owner if expert is not None}
        for row, chosen in enumerate(rows):
            faults.extend((layer, row, expert) for expert in chosen if expert not in resident)
    return faults


def make_zero_stall_engine(drive, stream, pager):
    import ttnn
    from .drive import FusedDecodeTrace, StreamingFFN
    from .model import row_norm

    class ZeroStallPlan(FusedDecodeTrace):
        def __init__(self):
            self.drive, self.pager, self.input_stream = drive, pager, stream
            self.stages, self.traces = [], []
            # With the compressed state on the cards no host stop falls inside a
            # layer, so data flows through trace temporaries and only each
            # segment's last output survives in a persistent buffer.
            self.lean = bool(getattr(drive, "device_compressed_live", False))
            self.cpu_misses = getattr(drive, "cpu_misses", False) if self.lean else False
            # Slices serve every pick the full bank lacks, so the one route is the true one.
            self.card_slices = self.lean and getattr(drive, "card_slices", False)
            self.true_overrides = {}
            self.count_programs = self.collect_diagnostics = self.granular = False
            self.diagnostics, self.last_boundary_stats = [], []
            if any(not isinstance(block.ffn, StreamingFFN) for block in drive.model.blocks):
                raise ValueError("Zero-stall traces require streaming MoE")
            if any(
                getattr(hc, "hc_backend", None) != "fused"
                for block in drive.model.blocks
                for hc in (block.attn_hc, block.ffn_hc)
            ):
                raise ValueError("Zero-stall traces require fused HC")
            if not set(drive.compressed_state.kv_sources).issubset(drive.compressed_state.index_sources):
                raise ValueError("KV sources must provide current index inputs")
            try:
                if self.lean:
                    for block in drive.model.blocks:
                        block.attention.ring_slot = drive.device_compressed.slot
                        block.attention.inverse_rotation = drive.device_compressed.inverse_rotation
                current, previous = stream, drive.model.initial_pre
                for layer, block in enumerate(drive.model.blocks):
                    attention = block.attention
                    if getattr(attention, "oracle_mode", False) or getattr(attention, "frozen", False):
                        raise ValueError("Zero-stall capture refuses oracle/frozen attention")
                    if not getattr(block.ffn.backend.router, "_zero_stall", False):
                        raise ValueError("Resident-only router is not active")
                    stage, current, previous = self.plan_layer(layer, block, current, previous)
                    stage["compressed_live"] = hasattr(attention, "prepare_live_state")
                    stage["source"] = stage["compressed_live"] and drive.compressed_state.needs_inputs(layer)
                    stage["route_buffers"]["_true_picks"] = ttnn.clone(block.ffn.backend.router._true_picks)
                    if self.lean:
                        router = block.ffn.backend.router
                        router.picks_output = stage["route_buffers"]["_picks"]
                        if self.card_slices:
                            router.true_routing = True
                            router.weights_output = stage["route_buffers"]["_weights"]
                    if stage["compressed_live"]:
                        stage["projection"] = tuple(ttnn.clone(x) for x in attention.project_input(stage["attn_x"]))
                    self.stages.append(stage)
                self.groups = partition_sources(self.stages)
                self.source_groups = [group for group in self.groups if group[0]["source"]]
                self.initial_group = self.groups[0] if not self.groups[0][0]["source"] else []
                if any(stage["compressed_live"] for stage in self.initial_group):
                    raise ValueError("Compressed layers require a preceding current-token source")
                self.head_stream, self.head_pre = ttnn.clone(current), ttnn.clone(previous)
                self.output = ttnn.clone(drive.model.head(drive.model.blocks[-1].ffn_hc.pre(current, previous)))
                self.routes = ttnn.clone(self.concat_routes())
                if self.cpu_misses:
                    from .cpu_miss import prepare_host_outputs

                    prepare_host_outputs(self)
                # Warm every combined shape/copy before any capture owns scratch.
                self.initial_segment()
                for index in range(len(self.source_groups)):
                    self.segment(index)
                if self.cpu_misses:
                    self.capture_layers()
                else:
                    self.initial_trace = self.capture(self.initial_segment)
                    for index, group in enumerate(self.source_groups):
                        group[0]["body_trace"] = self.capture(lambda index=index: self.segment(index))
            except BaseException:
                self.close()
                raise
            finally:
                if self.lean:
                    # Captures hold the slot program; eager prefill goes back to the mask.
                    for block in drive.model.blocks:
                        block.attention.ring_slot = None
                        router = block.ffn.backend.router
                        router.picks_output = router.weights_output = None
                        router.true_routing = False

        def plan_ffn(self, block, x):
            return block.ffn(x, trace_safe=True)

        def previous(self, stage):
            layer = stage["layer"]
            if layer == 0:
                return self.input_stream, drive.model.initial_pre
            prior = self.stages[layer - 1]
            return prior["output"], prior["ffn_pre"]

        def prefix(self, stage):
            self.phase(stage, "engram")
            self.phase(stage, "attention_hc")
            if stage["compressed_live"]:
                for value, destination in zip(
                    stage["block"].attention.project_input(stage["attn_x"]), stage["projection"]
                ):
                    ttnn.copy(value, destination)

        def source_prefix(self, stage):
            self.copy_inputs(stage, *self.previous(stage))
            self.prefix(stage)

        def live_a(self, stage):
            if not stage["source"]:
                self.prefix(stage)
            if stage["compressed_live"]:
                _, query, kv = stage["projection"]
                ttnn.copy(stage["block"].attention.finish_attention(query, kv), stage["attn_output"])
            else:
                self.phase(stage, "attention")
            for phase in ("attention_post", "ffn_hc", "router"):
                self.phase(stage, phase)

        def concat_routes(self):
            # Concatenate along rows, preserving the small six-ID last axis.
            return ttnn.concat(
                [stage["route_buffers"][key] for key in ("_picks", "_true_picks") for stage in self.stages], dim=2
            )

        def body(self, group, *, final):
            for stage in group:
                if not stage["source"]:
                    self.copy_inputs(stage, *self.previous(stage))
                self.live_a(stage)
                self.part_b(stage)
            if final:
                last = self.stages[-1]
                self.copy_head(last["output"], last["ffn_pre"])
                self.head()
                ttnn.copy(self.concat_routes(), self.routes)

        def head(self):
            if getattr(drive, "device_token_max", None) is None:
                return super().head()
            from .fused.token_max import token_max

            model = drive.model
            collapsed = model.blocks[-1].ffn_hc.pre(self.head_stream, self.head_pre)
            token_max(model.head.local(collapsed), drive.device_token_max)

        def read_token(self):
            from .fused.token_max import read_token_max

            return read_token_max(drive.device_token_max, drive.model.head.weight.shape[-1])

        def lean_a(self, stage, stream, previous):
            """A layer up to its router output."""
            block = stage["block"]
            attention, router = block.attention, block.ffn.backend.router
            epsilon = drive.model.config.norm_eps
            residual = stage["engram"](stream, stage["rows"]) if stage["engram"] else stream
            attn_pre, attn_post, attn_comb = block.attn_hc.mixes(residual)
            x = row_norm(
                block.attn_hc.pre(residual, previous),
                block.attn_norm_row,
                epsilon=epsilon,
                kernel=block.attn_hc.kernel,
            )
            if stage["compressed_live"]:
                qr, query, kv = attention.project_input(x)
                if stage["source"]:
                    drive.device_compressed.step(
                        stage["layer"], x, qr, attention.rotation, attention.compressed, attention.compressed_mask
                    )
                attn_output = attention.finish_attention(query, kv)
            else:
                attn_output = attention(x)
            mid = block.attn_hc.post(attn_output, residual, attn_post, attn_comb)
            ffn_pre, ffn_post, ffn_comb = block.ffn_hc.mixes(mid)
            x = row_norm(
                block.ffn_hc.pre(mid, attn_pre),
                block.ffn_norm_row,
                epsilon=epsilon,
                kernel=block.ffn_hc.kernel,
            )
            router.forward(x)
            return dict(x=x, mid=mid, ffn_pre=ffn_pre, ffn_post=ffn_post, ffn_comb=ffn_comb)

        def lean_b(self, stage, context):
            """The rest of a layer. The expert total takes any host-computed experts before its reduce."""
            block = stage["block"]
            backend = block.ffn.backend
            router, x = backend.router, context["x"]
            routed = backend.routed(x, router._weights, router._picks, slices=self.card_slices)
            total = ttnn.add(ttnn.typecast(routed, ttnn.float32), backend.shared_expert(x))
            if stage.get("host_output") is not None:
                total = ttnn.add(total, stage["host_output"])
            ffn_output = backend.combine_resident(total)
            return block.ffn_hc.post(ffn_output, context["mid"], context["ffn_post"], context["ffn_comb"]), context["ffn_pre"]

        def lean_stage(self, stage, stream, previous):
            return self.lean_b(stage, self.lean_a(stage, stream, previous))

        def lean_tail(self, stream, previous):
            model = drive.model
            collapsed = model.blocks[-1].ffn_hc.pre(stream, previous)
            if getattr(drive, "device_token_max", None) is None:
                ttnn.copy(model.head(collapsed), self.output)
            else:
                from .fused.token_max import token_max

                token_max(model.head.local(collapsed), drive.device_token_max)
            ttnn.copy(self.lean_routes(), self.routes)

        def capture_layers(self):
            """Two traces a layer, split at the router, so the host can see every route before its experts run.

            A layer's temporaries feed its second trace and the next layer, so they stay held until those
            are captured. The replay order is fixed, and only the host writes between the two traces.
            """
            stream, previous = self.input_stream, drive.model.initial_pre
            held = None
            for stage in self.stages:
                router = stage["block"].ffn.backend.router
                router.true_routing = True
                router.picks_output = stage["route_buffers"]["_picks"]
                router.weights_output = stage["route_buffers"]["_weights"]
                context = {}
                stage["trace_a"] = self.capture(lambda: context.update(self.lean_a(stage, stream, previous)))
                stage["host_input"] = context["x"]
                results = []
                stage["trace_b"] = self.capture(lambda: results.extend(self.lean_b(stage, context)))
                held = (context, stream, previous)
                stream, previous = results
            self.tail_trace = self.capture(lambda: self.lean_tail(stream, previous))
            del held

        def lean_routes(self):
            picks = [stage["route_buffers"]["_picks"] for stage in self.stages]
            true = [stage["block"].ffn.backend.router._true_picks for stage in self.stages]
            return ttnn.concat(picks + true, dim=2)

        def lean_segment(self, group, stream, previous, *, final):
            for stage in group:
                stream, previous = self.lean_stage(stage, stream, previous)
            if not final:
                ttnn.copy(stream, group[-1]["output"])
                ttnn.copy(previous, group[-1]["ffn_pre"])
                return
            self.lean_tail(stream, previous)

        def initial_segment(self):
            if self.lean:
                return self.lean_segment(
                    self.initial_group,
                    self.input_stream,
                    drive.model.initial_pre,
                    final=not self.source_groups,
                )
            if self.initial_group:
                self.body(self.initial_group, final=not self.source_groups)
            if self.source_groups:
                self.source_prefix(self.source_groups[0][0])

        def segment(self, index):
            final = index == len(self.source_groups) - 1
            if self.lean:
                prior = self.source_groups[index - 1] if index else self.initial_group
                return self.lean_segment(self.source_groups[index], prior[-1]["output"], prior[-1]["ffn_pre"], final=final)
            self.body(self.source_groups[index], final=final)
            if not final:
                # No host operation separates this body's output and the next
                # source projection: both belong to this same captured segment.
                self.source_prefix(self.source_groups[index + 1][0])

        def native_segment_specs(self):
            result = []
            all_groups = [self.initial_group] + self.source_groups
            traces = [self.initial_trace] + [group[0]["body_trace"] for group in self.source_groups]
            for index, (bodies, trace) in enumerate(zip(all_groups, traces)):
                following = self.source_groups[index][0] if index < len(self.source_groups) else None
                following = None if self.lean else following
                layers = [stage["layer"] for stage in bodies]
                result.append(
                    dict(trace=trace, touched=layers + ([following["layer"]] if following else []), bodies=layers)
                )
            return result

        def begin_live(self, stream):
            boundary = self.pager.begin_token()
            if stream is not self.input_stream:
                ttnn.copy(stream, self.input_stream)
            return boundary

        def prepare_source_group(self, index):
            if getattr(drive, "device_compressed_live", False):
                return 0.0
            started = time.perf_counter()
            for stage in self.source_groups[index]:
                if stage["compressed_live"]:
                    self.prepare_live_stage(stage)
            return (time.perf_counter() - started) * 1000

        def prepare_live_stage(self, stage):
            attention = stage["block"].attention
            attention.prepare_live_state(
                stage["attn_x"] if stage["source"] else None, stage["projection"][0] if stage["source"] else None
            )

        def finish_live(
            self,
            *,
            boundary,
            host_ms,
            dispatch_ms,
            segment_completion_ms=0.0,
            reservation_ms=0.0,
            already_completed=False,
        ):
            drive = self.drive
            rolling = getattr(self.pager, "publication_mode", "boundary") == "rolling"
            started = time.perf_counter()
            if not rolling and not already_completed:
                ttnn.synchronize_device(drive.mesh, cq_id=0)
            wait_ms = (time.perf_counter() - started) * 1000 + segment_completion_ms
            started = time.perf_counter()
            rows = ttnn.to_torch(ttnn.get_device_tensors(self.routes)[0]).reshape(2, len(self.stages), 6).tolist()
            read_ms = (time.perf_counter() - started) * 1000
            selected, true = rows
            if self.cpu_misses:
                # The cards ran the true picks, less the ones the host computed.
                true = [self.true_overrides.get(index, picks) for index, picks in enumerate(selected)]
            maps = self.pager.token_residency() if rolling else None
            if self.card_slices:
                true, selected = selected, [
                    resident_stand_ins(picks, backend.residency if maps is None else maps[index])
                    for index, (picks, backend) in enumerate(zip(selected, (s["block"].ffn.backend for s in self.stages)))
                ]
            substitutions = validate_routes(
                selected,
                true,
                [s["block"].ffn.backend for s in self.stages],
                residencies=maps,
            )
            # Preserve the existing diagnostic surface without another read.
            import torch

            for stage, picks in zip(self.stages, selected):
                stage["block"].ffn.last_picks = torch.tensor(picks, dtype=torch.int64)
            # Only the hybrid asks the pager for what the token missed.
            asked = selected if self.cpu_misses in ("cpu", "wait") else true
            end_stats = self.pager.end_token(true_picks=asked, selected_picks=selected) or {}
            boundary.update(end_stats)
            return self.output, dict(
                paging_ms=0.0,
                misses=0,
                host_state_ms=host_ms,
                traces=len(self.traces),
                zero_stats=dict(
                    boundary,
                    substitutions=substitutions,
                    true_picks=true,
                    selected_picks=selected,
                    route_readback_ms=read_ms,
                    replay_dispatch_ms=max(0.0, dispatch_ms - segment_completion_ms - reservation_ms),
                    segment_completion_ms=segment_completion_ms,
                    segment_reservation_ms=reservation_ms,
                    completion_wait_ms=wait_ms,
                    compressed_host_ms=host_ms,
                    source_boundaries=sum(s["source"] for s in self.stages),
                    groups=len(self.groups),
                    segment_schedule="initial-then-source-body-next-prefix",
                    trace_layout="source-tail-fused",
                ),
            )

        def replay_live(self, stream):
            boundary = self.pager.begin_token()
            rolling = getattr(self.pager, "publication_mode", "boundary") == "rolling"
            segment_completion_ms = reservation_ms = 0.0

            def execute(trace):
                nonlocal segment_completion_ms, reservation_ms
                operation = lambda: ttnn.execute_trace(drive.mesh, trace, cq_id=0, blocking=False)
                if not rolling:
                    return operation()
                if trace == self.initial_trace:
                    bodies = self.initial_group
                    following = self.source_groups[0][0] if self.source_groups else None
                else:
                    index = next(i for i, group in enumerate(self.source_groups) if group[0]["body_trace"] == trace)
                    bodies = self.source_groups[index]
                    following = self.source_groups[index + 1][0] if index + 1 < len(self.source_groups) else None
                body_layers = [stage["layer"] for stage in bodies]
                following = None if self.lean else following
                touched = body_layers + ([following["layer"]] if following is not None else [])
                reserved, completed = execute_reserved_segment(
                    self.pager, touched, body_layers, operation, lambda: ttnn.synchronize_device(drive.mesh, cq_id=0)
                )
                reservation_ms += reserved
                segment_completion_ms += completed

            try:
                if stream is not self.input_stream:
                    ttnn.copy(stream, self.input_stream)

                def prepare(stage):
                    if not getattr(drive, "device_compressed_live", False):
                        self.prepare_live_stage(stage)

                def finish(host_ms, dispatch_ms):
                    return self.finish_live(
                        boundary=boundary,
                        host_ms=host_ms,
                        dispatch_ms=dispatch_ms,
                        segment_completion_ms=segment_completion_ms,
                        reservation_ms=reservation_ms,
                    )

                return replay_groups(
                    self.source_groups,
                    initial_trace=self.initial_trace,
                    execute=execute,
                    prepare=prepare,
                    finish=finish,
                )
            except BaseException as error:
                self.pager.abort_token(error)
                raise

    return ZeroStallPlan()
