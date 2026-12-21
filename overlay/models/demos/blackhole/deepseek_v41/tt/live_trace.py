"""Live paging traces with explicit current-token compressed-state boundaries.

Compute timing is a nonpaging wall-time residual, including preparation,
readbacks and dispatch. It is not a measurement of device cycles.
"""

import json
import os
import time
from contextlib import contextmanager
from functools import wraps
from threading import Lock, get_ident


def _serialized(function):
    @wraps(function)
    def call(self, *args, **kwargs):
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("Live trace already running")
        try:
            return function(self, *args, **kwargs)
        finally:
            self._lifecycle.release()

    return call


class LiveDecodeTrace:
    """Lazily capture a prefix transaction; every replay consumes a real token."""

    _closing = False
    prompt_pass_observer = None

    def __init__(
        self,
        drive,
        *,
        native=False,
        num_command_queues=1,
        rows=None,
        prefill_rows=None,
        prefill_settle=0.0,
        prefill_keep=0,
        prefill_dense=False,
        decode_dense=False,
        prefill_retries=(0, 0, 0.0),
        prefill_read_ahead=False,
        short_rows=(),
        row_select=None,
        prefill_select=None,
    ):
        if not getattr(drive, "live_generation_ready", False):
            raise ValueError("Live traces require a live compressed generation drive")
        if native and num_command_queues != 2:
            raise ValueError("Native live replay requires two command queues")
        if native and any(
            (
                hasattr(getattr(getattr(block, "ffn", None), "backend", None), "_zero_inactive_slots")
                or getattr(getattr(getattr(block, "ffn", None), "backend", None), "_poisoned", False)
            )
            for block in getattr(getattr(drive, "model", None), "blocks", ())
        ):
            raise ValueError("Native live replay cannot attach to zero-stall inactive slots")
        if getattr(drive, "zero_stall", False) and num_command_queues != 2:
            raise ValueError("Zero-stall replay requires two queues")
        if native and getattr(drive, "zero_stall", False):
            from .zero_stall_native import native_zero_capabilities

            if not native_zero_capabilities()["available"]:
                raise RuntimeError("Native zero replay requires compiled append_trace support")
        if rows is not None and not getattr(drive, "zero_stall", False):
            raise ValueError("Row passes run on the zero-stall path")
        if prefill_rows is not None and (rows is None or getattr(drive, "device_compressed", None) is None):
            raise ValueError("Row prefill needs row decode and compressed state on the cards")
        self._zero_pager = self._zero_original = None
        self.rows, self.prefill_rows = rows, prefill_rows
        self.short_rows = tuple(sorted(set(short_rows)))
        if any(not 1 <= value < (rows or 0) for value in self.short_rows):
            raise ValueError("Shorter decode plans must be smaller than the row plan")
        self.row_engines = {}
        if prefill_keep and not native:
            raise ValueError("Prompt skip runs on the native trace runner")
        self.prefill_engine = None
        self.encoder_engine = None
        self.prefill_settle = prefill_settle
        self.prefill_keep = prefill_keep
        self.prompt_trace_rows = None
        if prefill_rows == 32 and prefill_keep:
            from .prompt_trace import admitted_rows

            width = admitted_rows()
            if width > 32:
                self.prompt_trace_rows = width
        self.prefill_dense = prefill_dense
        # Decode keeps [1,R,4,D] unless asked. Dense is the [1,4,R,D] tile-band mixers.
        self.decode_dense = decode_dense or os.environ.get("QWEN38_DS41_DECODE_DENSE", "") == "1"
        self.prefill_read_ahead = prefill_read_ahead or os.environ.get("QWEN38_DS41_PROMPT_PREP_PIPE") == "1"
        self.prefill_retries, self.prefill_retry_misses, self.prefill_retry_settle = prefill_retries
        self.native, self.num_command_queues = native, num_command_queues
        self._lifecycle = Lock()
        self.drive, self.engine = drive, None
        self.poisoned = self.closed = False
        self.last_stats = {}
        self.capture_ms = 0.0
        self._capture_modes = None
        # Set before capture when a decode pass may be replayed on the true experts.
        self.exact_active = False
        self.exact_restore_pair = False
        # Prompt selection stays shared unless this argument or QWEN38_DS41_PREFILL_SELECT says otherwise.
        from .row_select import prefill_select_mode, row_select_mode

        self.decode_select = row_select_mode(row_select) if rows is not None else "shared"
        self.prefill_select = prefill_select_mode(prefill_select) if prefill_rows is not None else "shared"

    def _usable(self):
        if self.closed:
            raise RuntimeError("Live trace is closed")
        if self.poisoned:
            raise RuntimeError("Live trace is poisoned after an incomplete token")

    def _row_plan(self, rows, position, *, prefill=False, binds_draft=True):
        from .row_plan import RowPlan

        return RowPlan(
            self.drive,
            self._zero_pager,
            rows,
            position,
            device_draft=getattr(self.drive, "device_draft", None),
            prefill=prefill,
            dense=(prefill and self.prefill_dense) or (not prefill and self.decode_dense),
            skip=prefill and self.prefill_keep > 0,
            binds_draft=binds_draft,
            row_select=self.decode_select,
            prefill_select=self.prefill_select,
        )

    def _native_plan(self, plan, position):
        from .zero_stall_native import NativeZeroPlan

        if plan.cards is not None:
            # The warm walk wrote only slots at or past this position; the caches' prefix comes now.
            plan.cards.seed(self.drive.compressed_state, position)
        if not self.native:
            return plan
        try:
            return NativeZeroPlan(plan, num_command_queues=self.num_command_queues)
        except BaseException:
            plan.close()
            raise

    def _build_rows(self, position):
        """Capture the row plans. A warm walk touches only its own pass's ring slots."""
        print(
            "ROW_SELECT " + json.dumps({"decode": self.decode_select, "prefill": self.prefill_select}),
            flush=True,
        )
        self._activate_zero()
        cards = getattr(self.drive, "device_compressed", None)
        self.drive.device_compressed_live = cards is not None and position + self.rows <= cards.capacity
        if self.prefill_rows is not None and position:
            raise ValueError("Row plans for prefill are captured before the first token")
        decode = self._row_plan(self.rows, position)
        prefill, shorter = None, {}
        try:
            for rows in self.short_rows:
                shorter[rows] = self._row_plan(rows, position, binds_draft=False)
            if self.prefill_rows is not None:
                prefill = self._row_plan(self.prefill_rows, position, prefill=True)
            # All persistent buffers exist before the first capture.
            decode.capture_traces()
            for plan in shorter.values():
                plan.capture_traces()
            if prefill is not None:
                prefill.capture_traces()
        except BaseException:
            for plan in (decode, *shorter.values(), *(() if prefill is None else (prefill,))):
                plan.close()
            raise
        self.engine = self._native_plan(decode, position)
        if shorter:
            self.row_engines = {self.rows: self.engine}
            for rows, plan in shorter.items():
                self.row_engines[rows] = self._native_plan(plan, position)
        if prefill is not None:
            self.prefill_engine = self._native_plan(prefill, position)
            if self.prefill_keep:
                from .row_plan import EncoderPlan
                from .zero_stall_native import NativeZeroPlan

                self.encoder_engine = NativeZeroPlan(EncoderPlan(prefill), num_command_queues=self.num_command_queues)
                self.drive._native_zero_plan = self.engine

    def _build(self, token_id, position):
        from .generation_state import capture_drive, restore_drive

        if self.rows is not None:
            return self._build_rows(position)
        zero = getattr(self.drive, "zero_stall", False)
        if zero:
            self._activate_zero()
        saved = capture_drive(self.drive)
        cards = getattr(self.drive, "device_compressed", None)
        self.drive.device_compressed_live = cards is not None and position < cards.capacity
        engine = None
        try:
            stream = self.drive.prepare_live(token_id, position)
            if zero:
                from .zero_stall_trace import make_zero_stall_engine

                engine = make_zero_stall_engine(self.drive, stream, self._zero_pager)
            else:
                engine = _make_engine(self.drive, stream)
        finally:
            try:
                if self._zero_pager is not None:
                    self._zero_pager.quiesce()
                restore_drive(self.drive, saved)
                if self.drive.device_compressed_live:
                    cards.push(self.drive.compressed_state, position)
                    shared = getattr(self.drive, "shared_attention_inputs", None)
                    if shared is not None:
                        shared.ring_by_slot = True
            except BaseException:
                if engine is not None:
                    engine.close()
                raise
        if self.native:
            if zero:
                from .zero_stall_native import NativeZeroPlan as NativePlan

                if getattr(engine, "cpu_misses", False):
                    from .cpu_miss import CpuMissPlan as NativePlan
            else:
                from .live_native import NativeLivePlan as NativePlan

            try:
                engine = NativePlan(engine, num_command_queues=self.num_command_queues)
            except BaseException:
                engine.close()
                raise
        self.engine = engine

    def _activate_zero(self):
        from .serving_bias import capture_paging, enable_zero_stall
        from .zero_stall_pager import ZeroStallPager

        if self._zero_pager is not None:
            raise RuntimeError("Zero-stall pager already attached")
        self.drive.preserve_paging_state = True
        self._zero_original = capture_paging(self.drive)
        try:
            self._zero_pager = ZeroStallPager(self.drive, cq_id=self.drive.zero_stall_pager_queue)
            for block in self.drive.model.blocks:
                enable_zero_stall(block.ffn.backend)
            # Earliest legal rolling publication: the resident-only controller
            # now exists, and prepare_live has not reserved a prompt map yet.
            install = getattr(self._zero_pager, "install_fid_pins", None)
            if install is not None:
                install()
            self._admit_installed_pin_ages()
            self._bind_active_zero_policy()
        except BaseException:
            self._deactivate_zero()
            raise

    def _admit_installed_pin_ages(self):
        """Give a pin loaded after the seed an age so the policy bind can copy it.

        The bind refuses an active expert that the synchronous pager has never
        aged. Pins that were already in the seed already have one. With the pin
        switches off this returns before it takes a lock.
        """
        pager = self._zero_pager
        if not getattr(pager, "_fid_pins", None):
            return
        layers = getattr(pager, "_fid_pin_layers", ())
        for layer, block in enumerate(self.drive.model.blocks):
            if layer >= len(layers) or not layers[layer]:
                continue
            backend, sync = block.ffn.backend, block.ffn.pager
            allowed = layers[layer]
            with sync._lock, backend._lock:
                for expert in (expert for owner in backend.residency for expert in owner if expert is not None):
                    if expert in allowed and expert not in sync._age:
                        sync._age[expert] = sync._clock

    def _bind_active_zero_policy(self):
        # Reserving a landing slot removes its prior expert from the active map.
        # The synchronous policy owns a copy: bind it before snapshot/capture so
        # every age key and protected pick describes the actual active weights.
        planned = []
        for block in self.drive.model.blocks:
            backend, pager = block.ffn.backend, block.ffn.pager
            with pager._lock, backend._lock:
                residency = [list(owner) for owner in backend.residency]
                active = {expert for owner in residency for expert in owner if expert is not None}
                if not active.issubset(pager._age) or not pager._required.issubset(active):
                    raise ValueError("Zero-stall active policy would lose required picks or expert ages")
                planned.append((pager, residency, {expert: pager._age[expert] for expert in active}))
        for pager, residency, age in planned:
            with pager._lock:
                pager.residency, pager._age = residency, age

    def _deactivate_zero(self):
        if self._zero_pager is None and self._zero_original is None:
            return
        from .serving_bias import disable_zero_stall, restore_paging

        if self._zero_pager is not None:
            self._zero_pager.close()
            self._zero_pager = None
        if self._zero_original is not None:
            if not self._closing:
                restore_paging(self.drive, self._zero_original)
            for block in self.drive.model.blocks:
                disable_zero_stall(block.ffn.backend)
            self._zero_original = None

    def _hc_objects(self):
        model = getattr(self.drive, "model", None)
        return tuple(hc for block in getattr(model, "blocks", ()) for hc in (block.attn_hc, block.ffn_hc))

    def _mode_signature(self):
        return tuple(
            (id(hc), getattr(hc, "hc_backend", None), getattr(hc, "fused_stages", None)) for hc in self._hc_objects()
        )

    def _assert_capture_mode(self):
        if (
            self.engine is not None
            and self._capture_modes is not None
            and self._capture_modes != self._mode_signature()
        ):
            raise RuntimeError("HC mode changed while live captures remain active")

    def _prepare(self, token_id, position):
        self._assert_capture_mode()
        if self.engine is not None:
            return 0.0
        started = time.perf_counter()
        modes = self._mode_signature()
        self._build(token_id, position)
        if self.drive.next_position != position or modes != self._mode_signature():
            raise RuntimeError("Capture transaction changed its prefix or HC mode")
        self._capture_modes = modes
        self.capture_ms = (time.perf_counter() - started) * 1000
        return self.capture_ms

    @_serialized
    def prepare(self, token_id, position):
        """Capture before timing, restoring the prefix without consuming a token."""
        self._usable()
        if position != self.drive.next_position:
            raise ValueError("Live trace position differs from committed prefix")
        try:
            return self._prepare(token_id, position)
        except BaseException:
            self.poisoned = True
            self._release_captures()
            raise

    def _release_captures(self):
        try:
            if getattr(self.drive, "device_compressed_live", False) and self.engine is not None:
                # Host prefill and any later capture continue from the cards' rows.
                if not self._closing:
                    plan = getattr(self.engine, "plan", self.engine)
                    row_cards = getattr(plan, "cards", None)
                    if row_cards is not None:
                        row_cards.sync()
                    self.drive.device_compressed.pull(self.drive.compressed_state, self.drive.next_position)
                self.drive.device_compressed_live = False
                shared = getattr(self.drive, "shared_attention_inputs", None)
                if shared is not None:
                    shared.ring_by_slot = False
            if self._zero_pager is not None:
                pager = self._zero_pager
                try:
                    pager.close()
                finally:
                    self.drive.last_zero_stall_pager_stats = dict(
                        (pager.stats() if hasattr(pager, "stats") else getattr(pager, "last_stats", {})),
                        loads_completed=getattr(pager, "loads_completed", 0),
                        loads_reported=getattr(pager, "_reported_loads", 0),
                        drain_unreported_loads=(
                            getattr(pager, "loads_completed", 0) - getattr(pager, "_reported_loads", 0)
                        ),
                        poisoned=getattr(pager, "poisoned", False),
                    )
                self._zero_pager = None
            if self.encoder_engine is not None:
                self.encoder_engine.close()
                self.encoder_engine = None
            if self.prefill_engine is not None:
                self.prefill_engine.close()
                self.prefill_engine = None
            for engine in self.row_engines.values():
                if engine is not self.engine:
                    engine.close()
            self.row_engines = {}
            if self.engine is not None:
                self.engine.close()
            self._deactivate_zero()
            self.engine = None
            self._capture_modes = None
        except BaseException:
            self.poisoned = True
            raise

    @_serialized
    def release_captures(self):
        """Detach native residency and release traces, retaining wrapper options."""
        self._usable()
        self._release_captures()

    @contextmanager
    def composed_prefill(self):
        """Yield eager forwarding with captures absent and HC stages composed.

        An external callback cancellation leaves a valid committed prefix. Only
        failure of capture release, mode restoration, or actual forward poisons it.
        """
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("Live trace already running")
        saved, active, owner = [], False, get_ident()
        try:
            self._usable()
            self._release_captures()
            saved = [(hc, hc.fused_stages) for hc in self._hc_objects() if hasattr(hc, "fused_stages")]
            try:
                for hc, _ in saved:
                    hc.fused_stages = False
            except BaseException:
                self.poisoned = True
                raise
            active = True

            def forward(token_id, position):
                if not active or get_ident() != owner:
                    raise RuntimeError("Eager forward requires its owning prefill context")
                self._usable()
                try:
                    if position != self.drive.next_position:
                        raise ValueError("Live prefill position differs from committed prefix")
                    return self.drive.eager(self.drive.prepare_live(token_id, position))
                except BaseException:
                    self.poisoned = True
                    raise

            yield forward
        finally:
            active = False
            try:
                restore_error = None
                for hc, mode in saved:
                    try:
                        hc.fused_stages = mode
                    except BaseException as error:
                        restore_error = restore_error or error
                if restore_error is not None:
                    self.poisoned = True
                    raise restore_error
            finally:
                self._lifecycle.release()

    @_serialized
    def step(self, token_id, position):
        self._usable()
        if position != self.drive.next_position:
            raise ValueError("Live trace position differs from committed prefix")
        try:
            if getattr(self.drive, "device_compressed_live", False) and position >= self.drive.device_compressed.capacity:
                self._release_captures()
            capture_ms = self._prepare(token_id, position)
            started = time.perf_counter()
            stream = self.drive.prepare_live(token_id, position)
            output, stats = self.engine.replay_live(stream)
            if getattr(self.drive, "capture_main_taps", False):
                import torch

                plan = getattr(self.engine, "plan", self.engine)
                self.drive.last_main_taps = torch.cat(
                    [self.drive.read(stage["input"]).float().mean(dim=-2) for stage in plan.stages[-3:]],
                    dim=-1,
                )
            total_ms = (time.perf_counter() - started) * 1000
            self.last_stats = dict(
                stats,
                total_ms=total_ms,
                capture_ms=capture_ms,
                compute_ms=total_ms - stats["paging_ms"],
                prepare_stats=dict(getattr(self.drive, "last_prepare_stats", {})),
            )
            return output
        except BaseException:
            self.poisoned = True
            if self.engine is None:
                self._release_captures()
            raise

    def read_token(self):
        """The greedy token from the cards, or None when decode reads logits."""
        if getattr(self.drive, "device_token_max", None) is None:
            return None
        return self.engine.read_token()

    @_serialized
    def prepare_rows(self, position):
        """Capture the row plan now and return it, before the first draft needs it."""
        self._usable()
        try:
            capture_ms = self._prepare(0, position)
            return getattr(self.engine, "plan", self.engine), capture_ms
        except BaseException:
            self.poisoned = True
            raise

    @_serialized
    def step_rows(self, tokens, position):
        """Run one verification pass over R rows; the caller commits a prefix."""
        self._usable()
        if self.rows is None or (self.row_engines and len(tokens) not in self.row_engines):
            raise ValueError("Row pass requires a captured row count")
        if not self.row_engines and len(tokens) != self.rows:
            raise ValueError("Row pass requires the captured row count")
        if position != self.drive.next_position:
            raise ValueError("Live trace position differs from committed prefix")
        try:
            capture_ms = self._prepare(tokens[0], position)
            started = time.perf_counter()
            if self.row_engines:
                self._select_row_engine(len(tokens))
            plan = getattr(self.engine, "plan", self.engine)
            plan.budget = {}
            plan.prepare_host(tokens, position)
            prepared = time.perf_counter()
            # Snapshot only the ordinary pass. The redo restores that prior and
            # must not snapshot the row this pass already overwrote. The fused
            # replay is what writes the pair, so this stays in front of it.
            if self.exact_restore_pair:
                plan.restore_pair_prior()
                self.exact_restore_pair = False
            elif self.exact_active:
                plan.snapshot_pair_prior()
            _, stats = self.engine.replay_live(plan.input_stream)
            finished = time.perf_counter()
            self.last_stats = dict(
                stats,
                capture_ms=capture_ms,
                prepare_ms=(prepared - started) * 1000,
                replay_ms=(finished - prepared) * 1000,
                total_ms=(finished - started) * 1000,
            )
            return plan
        except BaseException:
            self.poisoned = True
            plan = getattr(self.engine, "plan", self.engine)
            if getattr(plan, "engram_deadlines", False):
                try:
                    plan.drain_layer_lookup()
                except BaseException:
                    pass
            raise

    def _select_row_engine(self, rows):
        """Decode plans share rings. Only the running pass's carry moves between them."""
        engine = self.row_engines[rows]
        if engine is self.engine:
            return
        current, nxt = self._decode_plan(), getattr(engine, "plan", engine)
        if current.cards is not None and nxt.cards is not None:
            nxt.cards.adopt(current.cards)
        self.engine = engine

    @_serialized
    def begin_row_prefill(self, position, *, ring_floor=0):
        """Capture on first use, and hand the partial pair over from decode.

        Layers past the last KV source see no raw row before ``ring_floor``, the first
        row that runs through them.
        """
        self._usable()
        if position != self.drive.next_position:
            raise ValueError("Live trace position differs from committed prefix")
        try:
            self._prepare(0, position)
            if getattr(self._prefill_plan(), "prompt_prep_pipe", False):
                self._prefill_plan().clear_prompt_inputs()
            self._prefill_plan().ring_floor = ring_floor
            if position:
                self._prefill_plan().cards.adopt(self._decode_plan().cards)
            if self._zero_pager is not None and (os.environ.get("DS41_PROMPT_PAGING") or os.environ.get("QWEN38_DS41_PROMPT_PAGING", "on")) == "off":
                self._zero_pager.prompt_paging_paused = True
                print('{"event": "prompt_paging_paused", "position": %d}' % position, flush=True)
        except BaseException:
            self.poisoned = True
            raise

    def _prefill_plan(self):
        return getattr(self.prefill_engine, "plan", self.prefill_engine)

    def _decode_plan(self):
        return getattr(self.engine, "plan", self.engine)

    def drain_inflight(self):
        """Finish CQ1, lookups, and pager writes before reset drops sequence state.

        reset_sequence already holds the lifecycle lock, so this does not take
        it again. An idle plan is a no-op: CQ1 is joined only when armed, and
        the pager returns at once when it is not writing. The ahead pool stays up.
        """
        seen = set()
        plans = []

        def add(plan):
            if plan is None or id(plan) in seen:
                return
            seen.add(id(plan))
            plans.append(plan)

        if self.prefill_engine is not None:
            add(self._prefill_plan())
        row_plans = [getattr(engine, "plan", engine) for engine in self.row_engines.values()]
        if row_plans:
            for plan in row_plans:
                add(plan)
        elif self.engine is not None:
            add(self._decode_plan())
        from .row_plan import drain_plan

        try:
            for plan in plans:
                drain_plan(plan)
        finally:
            pager = getattr(self, "_zero_pager", None)
            wait = getattr(pager, "wait_inflight", None)
            if callable(wait):
                wait()

    @_serialized
    def prefill_pass(self, tokens, consumed, position, *, read=False, ahead=None, encoder=False):
        """Run R rows and commit the first ``consumed``. Padding rows stay masked until overwritten."""
        self._usable()
        wide = getattr(self, "prompt_trace_rows", None)
        grouped = bool(encoder and wide not in (None, self.prefill_rows) and len(tokens) == wide)
        limit = wide if grouped else self.prefill_rows
        if len(tokens) != limit or not 1 <= consumed <= limit:
            raise ValueError("Prefill pass needs R rows and a committed count")
        if position != self.drive.next_position:
            raise ValueError("Live trace position differs from committed prefix")
        attribution = getattr(self.drive, "_prompt_attribution", None)
        if attribution is not None:
            attribution.check_prompt_quota(position)
        try:
            plan = self._prefill_plan()
            if attribution is not None:
                selected_engine = self.encoder_engine if encoder else self.prefill_engine
                attribution.begin_prompt(plan, selected_engine, consumed, position, encoder=encoder, read=read,
                                         read_ahead=ahead is not None)
            started = time.perf_counter()
            engine = self.encoder_engine if encoder else self.prefill_engine
            retries = 0 if encoder else self.prefill_retries
            for attempt in range(retries + 1):
                plan.budget = {}
                if grouped:
                    plan.prepare_prompt_groups(tokens, position)
                else:
                    plan.prepare_host(tokens, position, encoder=encoder)
                if ahead is not None and not attempt:
                    plan.read_ahead(*ahead)
                prepared = time.perf_counter()
                _, stats = engine.replay_live(plan.input_stream)
                replayed = time.perf_counter()
                if attribution is not None:
                    attribution.prompt_attempt(attempt, prepared, replayed, stats)
                # A partial compressed pair sits in buffers this pass rewrote, so only a pass
                # from an even position can run again.
                if (
                    attempt == retries
                    or position % 2
                    or plan.row_misses(consumed) <= self.prefill_retry_misses * consumed
                ):
                    break
                plan.learn(consumed)
                self._zero_pager.settle_prompt(self.prefill_retry_settle)
            if self.prompt_pass_observer is not None and not encoder:
                self.prompt_pass_observer(plan, position, consumed)
            prediction = None
            if read:
                last = consumed - 1
                prediction = plan.tokens()[last] if plan.token_rows is not None else int(plan.logits()[last].argmax())
            commit = plan.commit(consumed)
            finished = time.perf_counter()
            self.last_stats = dict(
                stats,
                commit=commit,
                budget=dict(plan.budget),
                prepare_ms=(prepared - started) * 1000,
                replay_ms=(replayed - prepared) * 1000,
                finish_ms=(finished - replayed) * 1000,
                total_ms=(finished - started) * 1000,
            )
            if attribution is not None:
                attribution.finish_prompt(plan, started, prepared, replayed, finished)
            if grouped:
                from .prompt_trace import note_prompt_trace

                note_prompt_trace(consumed)
            return prediction
        except BaseException as error:
            if attribution is not None:
                attribution.abort_prompt(error)
            self.poisoned = True
            if getattr(self._prefill_plan(), "prompt_prep_pipe", False):
                try:
                    self._prefill_plan().clear_prompt_inputs()
                except BaseException:
                    pass
            raise

    @_serialized
    def end_row_prefill(self):
        self._usable()
        if self._zero_pager is not None:
            self._zero_pager.prompt_paging_paused = False
        try:
            if getattr(self._prefill_plan(), "prompt_prep_pipe", False):
                self._prefill_plan().clear_prompt_inputs()
            self._decode_plan().cards.adopt(self._prefill_plan().cards)
            started = time.perf_counter()
            if self._prefill_plan().route_check:
                print("ROUTE_CHECK " + json.dumps(self._prefill_plan().route_totals), flush=True)
            pages = self._zero_pager.settle_prompt(self.prefill_settle) if self.prefill_settle else 0
            self.last_stats = dict(settle_pages=pages, settle_ms=(time.perf_counter() - started) * 1000)
        except BaseException:
            self.poisoned = True
            raise

    @_serialized
    def reset_sequence(self):
        self._usable()
        try:
            self._assert_capture_mode()
            self.drain_inflight()
            if self.prefill_engine is not None:
                if getattr(self._prefill_plan(), "prompt_prep_pipe", False):
                    self._prefill_plan().clear_prompt_inputs()
                self.drive.soft_reset()
                plans = [getattr(engine, "plan", engine) for engine in self.row_engines.values()]
                for plan in (self._prefill_plan(), *(plans or [self._decode_plan()])):
                    plan.cards.carry_row = 0
                return
            if getattr(self.drive, "zero_stall", False):
                self._release_captures()
            self.drive.reset_sequence()
        except BaseException:
            self.poisoned = True
            raise

    def abandon_paging(self):
        """The model will not run again: close without rewriting expert pages or pulling state."""
        self._closing = True

    @_serialized
    def close(self):
        self._release_captures()
        self.closed = True


def _make_engine(drive, stream):
    # Imports stay lazy: constructing a protocol object does not open a device.
    import ttnn
    from .drive import FusedDecodeTrace, StreamingFFN

    class DevicePlan(FusedDecodeTrace):
        def __init__(self):
            if any(
                getattr(hc, "hc_backend", None) != "fused"
                for block in drive.model.blocks
                for hc in (block.attn_hc, block.ffn_hc)
            ):
                raise ValueError("Live traces require fused HC")
            if any(not isinstance(block.ffn, StreamingFFN) for block in drive.model.blocks):
                raise ValueError("Live traces require streaming MoE")
            if not set(drive.compressed_state.kv_sources).issubset(drive.compressed_state.index_sources):
                raise ValueError("Live trace source partition requires KV sources to provide current index inputs")
            self.drive, self.input_stream = drive, stream
            self.stages, self.traces = [], []
            self.count_programs = self.collect_diagnostics = self.granular = False
            self.diagnostics, self.last_boundary_stats = [], []
            try:
                previous, current = drive.model.initial_pre, stream
                # Exactly one actual forward updates host compression during planning.
                for layer, block in enumerate(drive.model.blocks):
                    attention = block.attention
                    if getattr(attention, "oracle_mode", False) or getattr(attention, "frozen", False):
                        raise ValueError("Live capture refuses frozen or oracle attention")
                    stage, current, previous = self.plan_layer(layer, block, current, previous)
                    stage["compressed_live"] = hasattr(attention, "prepare_live_state")
                    stage["source"] = stage["compressed_live"] and drive.compressed_state.needs_inputs(layer)
                    if stage["compressed_live"]:
                        stage["projection"] = tuple(
                            ttnn.clone(value) for value in attention.project_input(stage["attn_x"])
                        )
                    self.stages.append(stage)
                self.head_stream, self.head_pre = ttnn.clone(current), ttnn.clone(previous)
                self.output = ttnn.clone(drive.model.head(drive.model.blocks[-1].ffn_hc.pre(current, previous)))
                # Warm every shape/copy before any trace owns intermediate allocations.
                self.run_device_warm(stream)
                for stage in self.stages:
                    if stage["source"]:
                        stage["p_trace"] = self.capture(lambda stage=stage: self.prefix(stage))
                    stage["a_trace"] = self.capture(lambda stage=stage: self.live_a(stage))
                    self.admit(stage, require_warm=True)
                    stage["b_trace"] = self.capture(lambda stage=stage: self.part_b(stage))
                self.head_trace = self.capture(self.head)
            except BaseException:
                self.close()
                raise

        def prefix(self, stage):
            self.phase(stage, "engram")
            self.phase(stage, "attention_hc")
            if stage["compressed_live"]:
                for value, destination in zip(
                    stage["block"].attention.project_input(stage["attn_x"]), stage["projection"]
                ):
                    ttnn.copy(value, destination)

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

        def run_device_warm(self, stream):
            current, previous = stream, drive.model.initial_pre
            for stage in self.stages:
                self.copy_inputs(stage, current, previous)
                if stage["source"]:
                    self.prefix(stage)
                self.live_a(stage)
                self.admit(stage, require_warm=True)
                self.part_b(stage)
                current, previous = stage["output"], stage["ffn_pre"]
            self.copy_head(current, previous)
            self.head()

        def replay_live(self, stream):
            current, previous = stream, drive.model.initial_pre
            paging_ms = host_state_ms = 0.0
            misses = 0
            for stage in self.stages:
                self.copy_inputs(stage, current, previous)
                attention = stage["block"].attention
                if stage["source"]:
                    ttnn.execute_trace(drive.mesh, stage["p_trace"], cq_id=0, blocking=False)
                if stage["compressed_live"]:
                    started = time.perf_counter()
                    if stage["source"]:
                        attention.prepare_live_state(stage["attn_x"], stage["projection"][0])
                    else:
                        attention.prepare_live_state(None, None)
                    host_state_ms += (time.perf_counter() - started) * 1000
                ttnn.execute_trace(drive.mesh, stage["a_trace"], cq_id=0, blocking=False)
                admission = self.admit(stage, require_warm=False)
                paging_ms += admission["paging_ms"]
                misses += admission["misses"]
                ttnn.execute_trace(drive.mesh, stage["b_trace"], cq_id=0, blocking=False)
                current, previous = stage["output"], stage["ffn_pre"]
            self.copy_head(current, previous)
            ttnn.execute_trace(drive.mesh, self.head_trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(drive.mesh)
            return self.output, dict(
                paging_ms=paging_ms, host_state_ms=host_state_ms, misses=misses, traces=len(self.traces)
            )

    return DevicePlan()
