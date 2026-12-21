"""Synchronous live-device adapter with consume-on-decode sequence semantics."""

from __future__ import annotations


class DeviceEngine:
    def __init__(self, drive, *, capacity, vocab_size, synchronize, close=None, trace=None, prefill_phase=None):
        from ..tt.sequence_capacity import validate_capacity

        validate_capacity(capacity)
        if capacity > getattr(drive, "context_capacity", capacity):
            raise ValueError("device context exceeds drive allocation")
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("device vocabulary must be positive")
        if not drive.live_generation_ready:
            raise ValueError("device engine requires live compressed attention and token hashing")
        self.drive, self.capacity, self.vocab_size = drive, capacity, vocab_size
        self._synchronize, self._close, self.trace = synchronize, close, trace
        self._prefill_phase = trace if prefill_phase is None else prefill_phase
        self.poisoned, self.closed = False, False
        self.position, self.pending, self.prediction = 0, None, None
        # First answer tokens of a cold turn run the prefill path: every pick true, misses
        # loaded before the layer runs. The pager cannot keep up there on new content.
        self.blocking_tokens, self.blocking_left, self.blocking_log = 0, 0, []
        self.reset()

    @property
    def logical_position(self):
        return self.position + int(self.pending is not None)

    @property
    def residency_rows(self):
        """Rows of this sequence whose true expert picks have reached the pager."""
        return self.position

    def _usable(self):
        if self.poisoned or self.closed:
            raise RuntimeError("device engine is poisoned or closed")

    def _room(self, count):
        self._usable()
        if self.logical_position + count > self.capacity:
            raise ValueError("engine capacity exceeded")

    def _step(self, token, *, forward=None):
        from ..tt.generate import argmax

        try:
            if forward is not None:
                output = forward(token, self.position)
            elif self.trace is None:
                stream = self.drive.prepare_live(token, self.position)
                output = self.drive.eager(stream)
            else:
                output = self.trace.step(token, self.position)
            reader = getattr(self.trace, "read_token", None) if forward is None and self.trace is not None else None
            prediction = reader() if reader is not None else None
            if prediction is None:
                prediction = argmax(self.drive.read(output))
            self._synchronize()
            if self.drive.next_position != self.position + 1:
                raise RuntimeError("device sequence position drifted")
            if not 0 <= prediction < self.vocab_size:
                raise ValueError("device argmax exceeds vocabulary")
            self.position += 1
            self.prediction = prediction
            observer = getattr(self, "tap_observer", None)
            if observer is not None:
                observer(self.drive.last_main_taps, self.position - 1)
        except BaseException:
            self.poisoned = True
            raise

    def _flush(self):
        if self.pending is not None:
            self._step(self.pending)
            self.pending = None

    def reset(self):
        self._usable()
        try:
            if self.trace is None:
                self.drive.reset_sequence()
            else:
                self.trace.reset_sequence()
            self._synchronize()
        except BaseException:
            self.poisoned = True
            raise
        self.position, self.pending, self.prediction = 0, None, None
        from ..tt.session_lcp import PrefixMarks, publish_stride_gauges

        self._prefix_marks = PrefixMarks()
        self._stride_resumes = 0
        publish_stride_gauges(self._prefix_marks)

    def prefill(self, token_ids, on_event=None):
        ids = list(token_ids)
        if any(type(token) is not int or not 0 <= token < self.vocab_size for token in ids):
            raise ValueError("prefill token ids must fit the device vocabulary")
        self._room(len(ids))
        if not ids:
            return
        from ..tt.tap_dump import note_prefill_request

        note_prefill_request()
        if getattr(self._prefill_phase, "prefill_rows", None) is not None:
            return self._prefill_rows(ids, on_event)
        if self.pending is not None:
            if on_event:
                on_event({"phase": "prefill", "position": self.position, "pending": True})
            self._flush()
            self._note_stride()
        from contextlib import nullcontext

        context = getattr(self._prefill_phase, "composed_prefill", None)
        try:
            with context() if context is not None else nullcontext() as forward:
                for token in ids:
                    if on_event:
                        on_event({"phase": "prefill", "position": self.position})
                    self._step(token, forward=forward)
                    self._note_stride()
        except BaseException:
            # Callback cancellation leaves a valid partial prefix. Execution and
            # trace lifecycle faults publish poison at their owning boundary.
            if getattr(self._prefill_phase, "poisoned", False):
                self.poisoned = True
            raise
        if not self.blocking_left:
            self._capture()

    def _capture(self):
        # Capture before the first traced token, so the wait does not land inside decode.
        prepare = getattr(self.trace, "prepare", None)
        if prepare is not None and self.prediction is not None:
            try:
                prepare(self.prediction, self.position)
            except BaseException:
                self.poisoned = True
                raise

    def _prefill_rows(self, ids, on_event):
        """Passes of R rows on the cards. The pending token goes first, in the same passes."""
        trace = self._prefill_phase
        rows = getattr(trace, "prefill_rows", None)
        # Wider encoder chunks stay off unless the plan is the served 32-row prompt with a keep window.
        if rows == 32 and getattr(trace, "prefill_keep", 0):
            from ..tt.prompt_trace import admitted_rows

            wide = admitted_rows()
            if wide > rows:
                return self._prefill_rows_wide(ids, on_event, wide)
        from .speculative_engine import NOISE_TOKEN

        trace = self._prefill_phase
        tokens = ids if self.pending is None else [self.pending, *ids]
        self.pending = None
        rows = trace.prefill_rows
        log = getattr(self, "prefill_log", None)
        skipped = skipped_rows(len(tokens), getattr(trace, "prefill_keep", 0), rows)
        try:
            trace.begin_row_prefill(self.position, ring_floor=self.position + skipped if skipped else 0)
            start = 0
            while start < len(tokens):
                if on_event:
                    on_event({"phase": "prefill", "position": self.position})
                # One row brings a turn to an even position, so any later pass can run again.
                chunk = tokens[start : start + (1 if self.position % 2 and trace.prefill_retries else rows)]
                padded = chunk + [NOISE_TOKEN] * (rows - len(chunk))
                done = start + len(chunk)
                following = tokens[done : done + rows]
                ahead = None
                if following and getattr(trace, "prefill_read_ahead", False):
                    # While this pass runs, the next pass's Engram rows come in.
                    ahead = following + [NOISE_TOKEN] * (rows - len(following)), self.position + len(chunk)
                prediction = trace.prefill_pass(
                    padded,
                    len(chunk),
                    self.position,
                    read=done >= len(tokens),
                    ahead=ahead,
                    # A row past the floor has to reach the late layers, so a pass crossing it runs them all.
                    encoder=done <= skipped,
                )
                if log is not None:
                    log(self.position, len(chunk), trace.last_stats)
                self.position += len(chunk)
                self._note_stride()
                start += len(chunk)
            trace.end_row_prefill()
            if log is not None:
                log(self.position, 0, trace.last_stats)
        except BaseException:
            if getattr(trace, "poisoned", False):
                self.poisoned = True
            raise
        if not 0 <= prediction < self.vocab_size:
            self.poisoned = True
            raise ValueError("device argmax exceeds vocabulary")
        self.prediction = prediction

    def _prefill_rows_wide(self, ids, on_event, wide):
        """Encoder chunks of ``wide`` rows, then the same 32-row keep-window tail."""
        from .speculative_engine import NOISE_TOKEN

        from ..tt.prompt_trace import pass_spans

        trace = self._prefill_phase
        tokens = ids if self.pending is None else [self.pending, *ids]
        self.pending = None
        rows = trace.prefill_rows
        log = getattr(self, "prefill_log", None)
        skipped, spans = pass_spans(
            len(tokens),
            getattr(trace, "prefill_keep", 0),
            rows,
            wide,
            position=self.position,
            retries=bool(trace.prefill_retries),
        )
        try:
            trace.begin_row_prefill(self.position, ring_floor=self.position + skipped if skipped else 0)
            prediction = None
            for span in spans:
                if on_event:
                    on_event({"phase": "prefill", "position": self.position})
                chunk = tokens[span.start : span.end]
                padded = chunk + [NOISE_TOKEN] * (span.pad - len(chunk))
                ahead = None
                if span.ahead and getattr(trace, "prefill_read_ahead", False):
                    count, pad_to = span.ahead
                    following = tokens[span.end : span.end + count]
                    if following:
                        ahead = (
                            following + [NOISE_TOKEN] * (pad_to - len(following)),
                            self.position + span.take,
                        )
                prediction = trace.prefill_pass(
                    padded,
                    span.take,
                    self.position,
                    read=span.end >= len(tokens),
                    ahead=ahead,
                    encoder=span.encoder,
                )
                if log is not None:
                    log(self.position, span.take, trace.last_stats)
                self.position += span.take
                self._note_stride()
            trace.end_row_prefill()
            if log is not None:
                log(self.position, 0, trace.last_stats)
        except BaseException:
            if getattr(trace, "poisoned", False):
                self.poisoned = True
            raise
        if not 0 <= prediction < self.vocab_size:
            self.poisoned = True
            raise ValueError("device argmax exceeds vocabulary")
        self.prediction = prediction

    def begin_turn(self, cold):
        """Called before prefill. A turn that keeps its prefix has warm residency."""
        self.blocking_left = self.blocking_tokens if cold else 0
        self.blocking_log = []

    def note_prefix(self, position):
        from ..tt.session_lcp import note_prefix

        note_prefix(self, position)

    def _note_stride(self):
        from ..tt.session_lcp import note_stride

        note_stride(self)

    def rollback(self, keep):
        from ..tt.session_lcp import rollback

        return rollback(self, keep)

    def capture_session(self):
        from ..tt.session_park import capture_device

        return capture_device(self)

    def restore_session(self, saved):
        from ..tt.session_park import restore_device

        restore_device(self, saved)

    def _decode_blocking(self):
        import sys
        import time

        started = time.perf_counter()
        token = self.prediction
        context = getattr(self._prefill_phase, "composed_prefill", None)
        from contextlib import nullcontext

        try:
            with context() if context is not None else nullcontext() as forward:
                self._step(token, forward=forward)
        except BaseException:
            if getattr(self._prefill_phase, "poisoned", False):
                self.poisoned = True
            raise
        self.blocking_left -= 1
        misses = sum(block.ffn.last_stats["misses"] for block in self.drive.model.blocks)
        self.blocking_log.append((misses, round((time.perf_counter() - started) * 1000)))
        if not self.blocking_left:
            print(f"COLD_BLOCKING {self.blocking_log}", file=sys.stderr, flush=True)
            self._capture()
        return token

    def decode_next(self):
        from ..tt.host_roles import decode_roles_on, decode_window

        if not decode_roles_on():
            return self._decode_next_inner()
        with decode_window():
            return self._decode_next_inner()

    def _decode_next_inner(self):
        self._room(1)
        if self.prediction is None:
            raise ValueError("decode requires prefill")
        if self.blocking_left:
            return self._decode_blocking()
        self._flush()
        token = self.prediction
        self.pending = token
        return token

    def close(self):
        """Caller must first drain the shared server's device owner."""
        if self.closed:
            return
        self.closed = True
        import sys
        import time

        started = time.perf_counter()

        def mark(phase):
            print(f"close phase {phase} at {time.perf_counter() - started:.3f} s", file=sys.stderr, flush=True)

        for phase in (self.trace, self._prefill_phase):
            abandon = getattr(phase, "abandon_paging", None)
            if abandon is not None:
                abandon()
        if self.trace is not None:
            self.trace.close()
        if self._prefill_phase is not None and self._prefill_phase is not self.trace:
            self._prefill_phase.close()
        mark("traces")
        drain = getattr(self.drive, "close_engram_prefetch", None)
        if drain is not None:
            drain()
        mark("engram")
        leave_retained_pages_for_exit(self.drive)
        try:
            close_source_loaders(self.drive)
            mark("loaders")
        finally:
            if self._close is not None:
                self._close()
            mark("mesh")


def skipped_rows(tokens, keep, rows, *, minimum=1024):
    """Whole passes that may stop at the last KV source, keeping ``keep`` rows for the rest."""
    if not keep or tokens - keep < minimum:
        return 0
    return (tokens - keep) // rows * rows


def prefill_logger(path):
    """Append one JSON line per prefill pass: where the time went and what paged."""
    import json
    import time

    def log(position, consumed, stats):
        commit = stats.get("commit", {})
        walls = stats.get("native_trace_wall_ns") or []
        with open(path, "a") as out:
            out.write(
                json.dumps(
                    dict(
                        unix_time=time.time(),
                        position=position,
                        consumed=consumed,
                        prepare_ms=stats.get("prepare_ms"),
                        replay_ms=stats.get("replay_ms"),
                        finish_ms=stats.get("finish_ms"),
                        total_ms=stats.get("total_ms"),
                        segment_ms=[round(value / 1e6, 2) for value in walls],
                        budget={key: round(value, 2) for key, value in stats.get("budget", {}).items()},
                        substitutions=commit.get("substitutions"),
                        enqueued=commit.get("background_enqueued"),
                        loads=commit.get("background_loads"),
                        published=commit.get("published"),
                        settle_pages=stats.get("settle_pages"),
                        settle_ms=stats.get("settle_ms"),
                    )
                )
                + "\n"
            )

    return log


def attention_ring(args):
    """Raw ring rows: the window plus the widest pass, on a tile boundary."""
    from ..tt.row_plan import RING_ROWS

    rows = getattr(args, "prefill_rows", 0) or 0
    if not rows and not getattr(args, "mtp", False):
        return 0
    return max(RING_ROWS, 128 + (rows + 31) // 32 * 32)


def leave_retained_pages_for_exit(drive):
    for block in getattr(getattr(drive, "model", None), "blocks", ()):
        loader = getattr(getattr(getattr(block, "ffn", None), "pager", None), "loader", None)
        while loader is not None:
            if hasattr(loader, "release_on_close"):
                loader.release_on_close = False
            loader = getattr(loader, "loader", None)


def close_source_loaders(drive):
    """Drain CPU rows before snapshots, after the caller drains native workers."""
    drain = getattr(drive, "close_engram_prefetch", None)
    if drain is not None:
        drain()
    unlock = getattr(drive, "close_engram_memory_lock", None)
    if unlock is not None:
        unlock()
    seen, failure = set(), None
    for block in getattr(getattr(drive, "model", None), "blocks", ()):
        loader = getattr(getattr(getattr(block, "ffn", None), "pager", None), "loader", None)
        if loader is None or id(loader) in seen:
            continue
        seen.add(id(loader))
        close = getattr(loader, "close", None)
        if close is not None:
            try:
                close()
            except BaseException as error:
                if failure is None:
                    failure = error
    if failure is not None:
        raise failure


def resolved_device_options(drive, options, requested_hc_stages):
    """Report resolved per-boundary HC math alongside operator options."""
    from ..tt.serving_bias import bias_provenance

    backends = [getattr(getattr(block, "ffn", None), "backend", None) for block in drive.model.blocks]
    slots = [getattr(backend, "slot_ids", None) for backend in backends]
    resolved_slots = (
        None
        if not slots or any(value is None for value in slots)
        else [[len(owner) for owner in value] for value in slots]
    )
    return dict(
        options,
        resolved_expert_slots=resolved_slots,
        residency_bias_policy=bias_provenance(drive),
        engram_lock_proof=getattr(drive, "engram_lock_proof", None),
        requested_hc_stages=requested_hc_stages,
        resolved_fused_hc_stages=[
            bool(getattr(hc, "fused_stages", False))
            for block in drive.model.blocks
            for hc in (block.attn_hc, block.ffn_hc)
        ],
    )


def checkpoint_context_capacity(checkpoint, requested):
    """Validate the native text-config ceiling without importing the device runtime."""
    import json
    from ..tt.sequence_capacity import MAX_CONTEXT, validate_capacity

    metadata = json.loads((checkpoint / "config.json").read_text())
    # The multimodal checkpoint places its authoritative text limit in text_config.
    text_config = metadata.get("text_config")
    native_limit = text_config.get("max_position_embeddings") if isinstance(text_config, dict) else None
    try:
        validate_capacity(native_limit, limit=MAX_CONTEXT)
    except ValueError as error:
        raise ValueError("invalid or missing checkpoint context limit") from error
    validate_capacity(requested, limit=native_limit)
    return requested


def page_store_provenance(weights, root):
    """Expose the admitted converter identity and actual bundled helper artifact."""
    import hashlib
    import json
    from pathlib import Path
    from ..tt.streaming_support import source_store_identity

    root = Path(root).resolve()
    identity = source_store_identity(weights, root)
    result = dict(page_store_root=str(root), identity=identity)
    if identity.get("weight_rounding", "bf4") not in ("bf4", "bf2"):
        marker = json.loads((root / "FULL-STORE-READY").read_text())
        helper = root / marker["helper_file"]
        result["helper"] = dict(file=marker["helper_file"], sha256=hashlib.sha256(helper.read_bytes()).hexdigest())
    return result


def build_device_engine(args, *, vocab_size):
    import os
    import sys

    if os.environ.get("DS41_DEVICE_LEASE") != "1":
        raise RuntimeError("device serving requires the guarded hardware launcher")
    import json

    checkpoint_context_capacity(args.checkpoint, args.allocated_context)
    page_store = args.page_store_root or args.cache_root / "bf4"
    if not (page_store / "FULL-STORE-READY").is_file():
        raise ValueError("complete device expert page store is required")
    configured_vocab = json.loads((args.checkpoint / "inference/config.json").read_text())["vocab_size"]
    if type(configured_vocab) is not int or configured_vocab < 1 or vocab_size > configured_vocab:
        raise ValueError("tokenizer and checkpoint vocabulary do not match")
    vocab_size = configured_vocab
    import torch
    import ttnn
    from ..config import open_mesh
    from ..tt.drive import build_decode_model
    from ..tools.run_live_pins import model_options

    from ..tt.dma_safety import admit_transfer_runtime, validate_serving_transfer

    options = model_options(args)
    validate_serving_transfer(
        **{
            key: options[key]
            for key in (
                "expert_transfer",
                "table_publication",
                "source_cache_mode",
                "source_cache_bytes",
                "retain_source_pages",
            )
        }
    )
    admit_transfer_runtime(
        options["expert_transfer"],
        options["table_publication"],
        ttnn._ttnn.tensor,
        args.cache_root / "work/server" / f"dma-abort-{os.getpid()}.json",
    )
    if os.environ.get("QWEN38_DS41_HOST_ROLES") == "1":
        from ..tt.host_roles import configure

        configure(torch)
    else:
        if os.environ.get("QWEN38_DS41_HOST_ROLES_DECODE") == "1":
            from ..tt.host_roles import configure_layout

            configure_layout()
        torch.set_num_threads(args.threads)
    # The token thread must not wait out a pager thread's default 5 ms GIL slice.
    sys.setswitchinterval(float(os.environ.get("DS41_GIL_SLICE_SECONDS", "0.0005")))
    mode = getattr(args, "decode_mode", "traced")
    if mode not in ("eager", "traced", "native"):
        raise ValueError("invalid device decode mode")
    if mode == "native" and any(
        not hasattr(ttnn._ttnn.tensor, name) for name in ("NativeMoEResidency", "NativeMoETokenRunner")
    ):
        raise RuntimeError("native decode requires the qualified native runtime")
    if options.get("zero_stall") and mode not in ("traced", "native"):
        raise ValueError("Zero-stall serving requires traced or native decode")
    queues = 2 if mode == "native" or options.get("zero_stall") else 1
    mesh = open_mesh(
        trace_region_size=getattr(args, "trace_region_bytes", 512 * 1024**2) if mode != "eager" else 0,
        num_command_queues=queues,
    )

    def close():
        try:
            ttnn.close_mesh_device(mesh)
        finally:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

    drive, phase = None, None
    try:
        drive = build_decode_model(
            args.checkpoint,
            args.cache_root / "dense",
            mesh,
            ffn_backend="streaming",
            page_store_root=page_store,
            live_compressed=True,
            activation_quantization=args.activation_quantization,
            context_capacity=args.allocated_context,
            attention_ring=attention_ring(args),
            **model_options(args),
        )
        drive.keep_row_logits = getattr(args, "keep_row_logits", False)
        # Decode row plans also scan each row's candidates, for sampled requests (read only when a request samples).
        drive.device_token_top = getattr(args, "sampling", "off") == "on"
        drive.route_check = getattr(args, "route_check", False)
        from ..tt.live_trace import LiveDecodeTrace

        phase = LiveDecodeTrace(
            drive,
            native=mode == "native",
            num_command_queues=queues,
            rows=getattr(args, "mtp_rows", None),
            short_rows=getattr(args, "mtp_short_rows", ()),
            prefill_rows=getattr(args, "prefill_rows", None) or None,
            prefill_settle=getattr(args, "prefill_settle_seconds", 0.0),
            prefill_keep=getattr(args, "prefill_keep_rows", 0),
            prefill_read_ahead=getattr(args, "prefill_read_ahead", False),
            prefill_dense=getattr(args, "prefill_dense", False),
            decode_dense=getattr(args, "decode_dense", False),
            row_select=getattr(args, "row_select", None),
            prefill_select=getattr(args, "prefill_select", None),
            prefill_retries=(
                getattr(args, "prefill_retries", 0),
                getattr(args, "prefill_retry_misses", 0),
                getattr(args, "prefill_retry_settle", 0.0),
            ),
        )
        from ..tt.tap_dump import install_prefill_observer

        install_prefill_observer(phase)
        trace = phase if mode != "eager" else None
        owner = DeviceEngine(
            drive,
            capacity=args.allocated_context,
            vocab_size=vocab_size,
            synchronize=(
                (lambda: ttnn.synchronize_device(mesh, cq_id=0))
                if options.get("zero_stall")
                else (lambda: ttnn.synchronize_device(mesh))
            ),
            close=close,
            trace=trace,
            prefill_phase=phase,
        )
        from ..tt.dma_safety import transfer_provenance

        owner.device_options = resolved_device_options(
            drive,
            dict(model_options(args), activation_quantization=args.activation_quantization, decode_mode=mode),
            os.environ.get("DS41_HC_STAGES", "composed"),
        )
        if mode == "native" and options.get("zero_stall"):
            from ..tt.zero_stall_native import native_zero_capabilities

            owner.device_options["native_zero_runner"] = native_zero_capabilities()
        owner.device_options["expert_paging"] = transfer_provenance(drive, queues)
        owner.device_options["page_store"] = page_store_provenance(drive.weights, page_store)
        owner.device_options["startup_residency"] = getattr(drive, "startup_residency", None)
        if getattr(args, "prefill_log", None) is not None:
            owner.prefill_log = prefill_logger(args.prefill_log)
        return owner
    except BaseException:
        # Worker drain must succeed before any host snapshot or mesh release.
        if phase is not None:
            phase.close()
        try:
            close_source_loaders(drive)
        finally:
            close()
        raise
