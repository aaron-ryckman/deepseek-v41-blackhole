"""DeepSeek session implementing the shared HTTP server boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from types import SimpleNamespace

from ..tt.fidelity import COUNTERS, delta, env_int, env_on, guard_act_enabled, note_counter_error, note_dsml
from ..tt.fid_evict_adaptive import log_engine
from ..tt.session_lcp import common_prefix_len, enabled as lcp_enabled
from .runaway_guard import encode_calls_open, encode_nudge, load_guard, prompt_thinking, repetition_start


@dataclass
class Completion:
    token_ids: list[int]
    finish_reason: str
    prompt_tokens: int
    prefix_reused: int
    reset: bool
    prefill_tokens: int
    prefill_seconds: float
    ttft_seconds: float
    decode_seconds: float
    tokens_per_second: float | None
    position: int
    prefill_mode: str = "teacher_forced"
    prefill_forced_tokens: int = 0
    prefill_chunks: int = 0
    prefill_long_chunks: int = 0
    prefill_slabs: int = 0
    prefill_tail_rows: int = 0
    prefill_handoff_ms: float = 0
    mtp: object = None
    restored: bool = False
    fidelity: object = None

    def as_dict(self):
        result = asdict(self)
        for field in ("token_ids", "finish_reason", "prompt_tokens"):
            result.pop(field)
        result["prefix_restored"] = result.pop("restored")
        if result.get("fidelity") is None:
            result.pop("fidelity", None)
        return result


class _Cancelled(Exception):
    pass


class DS41ChatSession:
    def __init__(self, template, engine, *, context_limit=None):
        self.template = template
        self.engine = engine
        self.chain = engine
        self.context_limit = engine.capacity if context_limit is None else context_limit
        if not 0 < self.context_limit <= engine.capacity:
            raise ValueError("context limit must fit engine capacity")
        self.committed = []
        self.requests_served = 0
        self.last_tokens_per_second = None
        self.prefill_mode = "teacher_forced"
        self.chunk_trace_available = False
        # Non-None tells the shared HTTP server that this session samples (it then admits sampling fields).
        self.sampling = SimpleNamespace(kind="ds41_candidates") if getattr(engine, "sampling_ready", False) else None
        # Greedy inside tool-call markup for sampled requests (server/sampling.py); main sets it from --greedy-markup.
        self.greedy_markup = False
        self.mtp = getattr(engine, "mtp", None)
        self.mtp_chains = {}
        self.poisoned = False
        # Live phase for heartbeats. Held output does not update the assembler,
        # so the count has to live here and move on every committed token.
        self.reasoning_tokens = 0
        self.thinking_open = False
        # --prompt-end-logits: tell the engine when a request's prompt is in KV.
        self.prompt_end = False

    def render(self, messages, *, enable_thinking=True, reasoning_effort="high", tools=()):
        return self.template.apply_chat_template(
            messages, tools=tools, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort
        )

    def require_budget(self, prompt_tokens, max_tokens):
        remaining = self.context_limit - prompt_tokens
        if max_tokens is None:
            if remaining < 1:
                raise ValueError(
                    f"context_length_exceeded: prompt {prompt_tokens} leaves no room in context limit "
                    f"{self.context_limit}"
                )
            max_tokens = remaining
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if max_tokens > remaining:
            raise ValueError(
                f"context_length_exceeded: prompt {prompt_tokens} + max_tokens {max_tokens} "
                f"exceeds context limit {self.context_limit}"
            )
        return max_tokens

    def reset(self):
        self.engine.reset()
        self.committed = []

    def complete(
        self,
        token_ids,
        max_tokens,
        *,
        stop_ids=(),
        on_token=None,
        prefill_mode=None,
        think_budget=None,
        should_stop=None,
        sampling=None,
        speculative=None,
        mtp_drafts=None,
        vision=None,
        tools=(),
    ):
        ids = list(token_ids)
        max_tokens = self.require_budget(len(ids), max_tokens)
        if not ids:
            raise ValueError("prompt must contain at least one token")
        if self.poisoned or self.engine.poisoned:
            raise RuntimeError("engine is poisoned")
        sampler = None
        if sampling is not None and getattr(getattr(sampling, "parameters", sampling), "temperature", 0) != 0:
            if self.sampling is None:
                raise ValueError("this DeepSeek engine decodes greedily only")
            from .sampling import DS41Sampler

            sampler = DS41Sampler(
                sampling.parameters,
                sampling.generator,
                ids,
                vocab_size=getattr(self.engine, "vocab_size", None),
                decode=lambda token: self.template.decode([token], skip_special_tokens=False),
                greedy_markup=self.greedy_markup,
            )
            self._attach_dsml(sampler, ids, tools)
        if vision is not None:
            raise ValueError("DeepSeek CPU server supports text only")
        # Before any engine call: a bad interval, model file, or nudge encoding
        # fails the request instead of closing a think halfway through.
        guard = load_guard()
        nudge_ids = encode_nudge(self.template) if guard is not None else ()
        # Act stays off unless its own switch is on. Tool detection and the opener
        # encoding run before the engine, same as the nudge: a bad encoding fails
        # the request instead of closing a think halfway through.
        act = guard_act_enabled()
        has_tools = False
        opener_ids = ()
        if act and guard is not None:
            has_tools = _request_has_tools(tools, ids, self.template)
            if has_tools:
                opener_ids = tuple(encode_calls_open(self.template))
        # An open think is an explicit cap or a prompt that still has an
        # unmatched think-start. The cap is the only thing that forces a close
        # by length. The phase flag is the same with or without a cap, so a
        # held reply and a streamed reply count the same tokens.
        open_think = think_budget is not None or prompt_thinking(ids, self.template)
        guard_open = guard is not None and open_think
        if guard is not None:
            _zero_guard_counters()
        attribution = getattr(self.engine, "_device_attribution", None)
        if attribution is not None:
            attribution.begin_request()
        mtp_before = None if self.mtp is None else self.mtp.summary()
        fid_before = self._fidelity_snapshot()
        started = time.perf_counter()
        reused, did_reset = self._reuse_or_reset(ids)
        begin_turn = getattr(self.engine, "begin_turn", None)
        if begin_turn is not None:
            begin_turn(did_reset)
        if guard_open:
            self.engine.guard_watch = True
        fidelity_begin = getattr(self.engine, "fidelity_begin", None)
        if fidelity_begin is not None:
            fidelity_begin(thinking=open_think)
        set_sampler = getattr(self.engine, "set_sampler", None)
        if set_sampler is not None:
            # Every request sets its own (None for greedy), so nothing carries over from the request before.
            set_sampler(sampler)
        suffix = ids[reused:]
        generated = []
        finish = "length"
        prefill_seconds = ttft = 0.0
        prefilled = 0
        thinking_open = open_think
        reasoning_tokens = 0
        self.thinking_open = thinking_open
        self.reasoning_tokens = 0
        forcing_marker = False
        batch = []
        pending_forced = []
        held = []
        watch_guard = guard_open
        resample_max = _resample_budget()
        buffering = resample_max > 0
        attempt = 0
        act_fired = False
        act_finished = False
        act_loop_opened = False
        close_at = None
        act_hold = []

        def poll(event=None):
            reason = should_stop() if should_stop else None
            if reason:
                raise _Cancelled(reason)

        def flush_hold(hold):
            if not hold:
                return None
            if not on_token:
                hold.clear()
                return None
            try:
                for item in hold:
                    on_token(item)
            except OSError:
                hold.clear()
                return "disconnected"
            hold.clear()
            return None

        try:
            poll()
            before = time.perf_counter()
            if suffix:
                self.engine.prefill(suffix, on_event=poll)
                prefilled = len(suffix)
                self.committed.extend(suffix)
                if self.prompt_end:
                    self.engine.prompt_end()
            self._note_prefix()
            prefill_seconds = time.perf_counter() - before
            extension = list(self.committed)
            while True:
                if attempt:
                    generated = []
                    finish = "length"
                    batch = []
                    pending_forced = []
                    thinking_open = open_think
                    reasoning_tokens = 0
                    self.thinking_open = thinking_open
                    self.reasoning_tokens = 0
                    forcing_marker = False
                    held = []
                    act_hold = []
                    act_fired = False
                    act_finished = False
                    act_loop_opened = False
                    close_at = None
                    guard_open = watch_guard
                for _ in range(max_tokens):
                    poll()
                    forced = False
                    if pending_forced:
                        token = pending_forced.pop(0)
                        forced = True
                    elif thinking_open and think_budget is not None and reasoning_tokens >= think_budget:
                        # A hard think cap stays close-only, and it stops once the
                        # close token has cleared the phase. The nudge is for a guard fire.
                        token = self.template.think_end_id
                        forced = True
                    else:
                        token = None
                        if guard is not None and guard_open and not batch and guard.due():
                            hidden = getattr(self.engine, "guard_hidden_row", None)
                            guard.hidden = hidden() if callable(hidden) else None
                            markup = self._guard_markup(guard, sampler)
                            would_fire = guard.evaluate()
                            if would_fire:
                                outcome = guard.resolve(loop=_loop_latched(self.engine), markup=markup)
                            else:
                                outcome = "continue"
                            _record_guard(outcome, guard)
                            if outcome == "fire":
                                pending_forced = [self.template.think_end_id, *nudge_ids]
                                # Tools: the calls opener is forced in the same breath as the
                                # nudge, so the next sampled tokens are a call. No tools: v1.
                                if act and has_tools and opener_ids:
                                    pending_forced.extend(opener_ids)
                                    _record_act(guard_act_forced_calls=1)
                                if act:
                                    act_fired = True
                                token = pending_forced.pop(0)
                                forced = True
                        if token is None:
                            if not batch:
                                fidelity_tick = getattr(self.engine, "fidelity_tick", None)
                                if fidelity_tick is not None:
                                    fidelity_tick(thinking_open=thinking_open, reasoning_tokens=reasoning_tokens)
                                decode_batch = getattr(self.engine, "decode_batch", None)
                                budget = max_tokens - len(generated)
                                if thinking_open and think_budget is not None:
                                    budget = min(budget, max(1, think_budget - reasoning_tokens))
                                if guard is not None and guard_open and not guard.fired:
                                    until = guard.tokens_until_check()
                                    if until:
                                        budget = min(budget, until)
                                    taking = 1 if decode_batch is None or speculative is False else budget
                                    self.engine.guard_want_close = bool(until and taking >= until)
                                    self.engine.guard_watch = True
                                # A fire used to pin the budget at 1 for the rest of the reply.
                                # That pass proposes no drafts, so every later row was one
                                # token. One speculative pass is a few rows, and the loop
                                # trim below still rolls that pass back.
                                batch = (
                                    list(decode_batch(budget, stop_ids=stop_ids))
                                    if decode_batch is not None and speculative is not False
                                    else [self.engine.decode_next()]
                                )
                                if not batch:
                                    raise RuntimeError("decode returned an empty batch")
                                if guard is not None and guard_open:
                                    guard.observe(getattr(self.engine, "guard_last", None))
                                    self.engine.guard_last = None
                            token = batch.pop(0)
                    if forced:
                        forcing_marker = True
                        self.engine.prefill([token], on_event=poll)
                        # The target advanced. The drafter did not. Line it back up
                        # before the next pass proposes at the old position.
                        resync = getattr(self.engine, "resync_draft", None)
                        if callable(resync):
                            resync()
                        forcing_marker = False
                    if token == self.template.think_end_id:
                        thinking_open = False
                        self.thinking_open = False
                        guard_open = False
                        if guard is not None:
                            guard.close()
                            self.engine.guard_watch = False
                            self.engine.guard_want_close = False
                    elif thinking_open:
                        reasoning_tokens += 1
                        self.reasoning_tokens = reasoning_tokens
                    if guard is not None and guard_open:
                        guard.note_token(token)
                    self.committed.append(token)
                    if not ttft:
                        ttft = time.perf_counter() - started
                    if token in stop_ids:
                        finish = "stop"
                        break
                    generated.append(token)
                    if act_fired and close_at is None and token == self.template.think_end_id:
                        close_at = len(generated) - 1
                    if sampler is not None:
                        sampler.emitted(token)
                    if buffering:
                        held.append(token)
                    elif act_fired:
                        # Held until the reply stops, so a trimmed loop is not streamed.
                        act_hold.append(token)
                    elif on_token:
                        try:
                            on_token(token)
                        except OSError:
                            finish = "disconnected"
                            if batch:
                                self.reset()
                                batch = []
                            break
                    if act_fired and close_at is not None and not act_finished:
                        tail = generated[close_at + 1 :]
                        cut = repetition_start(tail)
                        if cut is not None:
                            self._trim_generated(
                                generated, close_at + 1 + cut, sampler, open_think, on_event=poll
                            )
                            if buffering:
                                # Resample already holds every token. Slicing it is the
                                # one stream. Copying the suffix as well would send it twice.
                                del held[len(generated) :]
                            else:
                                act_hold[:] = generated[close_at:] if close_at < len(generated) else []
                            batch = []
                            _record_act(guard_loop_breaks=1)
                            kept = generated[close_at + 1 :]
                            if (
                                has_tools
                                and opener_ids
                                and not act_loop_opened
                                and not self._tail_has_opener(kept, opener_ids)
                            ):
                                # The loop ate the reply before a call. Open one, once.
                                pending_forced = list(opener_ids)
                                act_loop_opened = True
                                _record_act(guard_act_forced_calls=1)
                            else:
                                act_finished = True
                                finish = "stop"
                                break
                    if not batch and attribution is not None and attribution.request_limit_reached():
                        attribution.stopped_at_request_limit()
                        finish = "length"
                        break
                if not buffering or finish not in ("stop", "length"):
                    stopped = flush_hold(act_hold)
                    if stopped:
                        finish = stopped
                    break
                # Redraw only a reply that stopped by itself on a broken DSML block.
                # max_tokens leaves finish "length". A guard fire is not a self-stop.
                # A loop break already ended the reply; redrawing it would prefill again.
                guard_stopped = guard is not None and bool(getattr(guard, "fired", False))
                self_stopped = finish == "stop" and not act_fired and not guard_stopped
                if self_stopped and not act_finished and self._reply_failed(generated):
                    note_dsml(dsml_parse_failures=1)
                    if attempt < resample_max:
                        note_dsml(dsml_resamples=1)
                        self._rewind_reply(extension, sampler, open_think, on_event=poll)
                        if sampler is not None:
                            sampler.restart_reply()
                        if guard is not None:
                            guard = load_guard()
                            if watch_guard and guard is not None:
                                self.engine.guard_watch = True
                        attempt += 1
                        continue
                stopped = flush_hold(act_hold)
                if stopped:
                    finish = stopped
                if on_token and held:
                    try:
                        for token in held:
                            on_token(token)
                    except OSError:
                        finish = "disconnected"
                break
        except _Cancelled as error:
            finish = str(error) if isinstance(error.args[0], str) else "cancelled"
            stopped = flush_hold(act_hold)
            if stopped:
                finish = stopped
            if buffering and held and on_token:
                try:
                    for token in held:
                        on_token(token)
                except OSError:
                    finish = "disconnected"
            # Cancellation during a partial prefill leaves engine rows without
            # a matching committed ledger, so discard that conversation state.
            if forcing_marker or prefilled != len(suffix) or batch:
                self.reset()
        except Exception:
            self.poisoned = True
            self.engine.poisoned = True
            raise
        finally:
            # No line unless this process was constructed with FID_EVICT=adaptive.
            log_engine(self.engine)
        elapsed = time.perf_counter() - started
        decode_seconds = max(0.0, elapsed - prefill_seconds)
        speed = len(generated) / decode_seconds if generated and decode_seconds else None
        self.requests_served += 1
        self.last_tokens_per_second = speed
        mtp_stats = None
        if self.mtp is not None:
            mtp_stats = self.mtp.summary()
            for key in (
                "drafts_proposed",
                "drafts_accepted",
                "verifier_passes",
                "generated_tokens",
                "draft_seconds",
                "verify_seconds",
            ):
                mtp_stats[key] -= mtp_before[key]
            proposed = mtp_stats["drafts_proposed"]
            mtp_stats["acceptance_rate"] = mtp_stats["drafts_accepted"] / proposed if proposed else None
            if sampler is not None:
                mtp_stats["sampled_draws"], mtp_stats["greedy_markup_rows"] = sampler.draws, sampler.greedy_rows
        fid_after = self._fidelity_snapshot()
        fidelity = delta(fid_before, fid_after) if fid_before is not None and fid_after is not None else None
        return Completion(
            generated,
            finish,
            len(ids),
            reused,
            did_reset,
            prefilled,
            prefill_seconds,
            ttft,
            decode_seconds,
            speed,
            len(self.committed),
            prefill_forced_tokens=prefilled,
            mtp=mtp_stats,
            fidelity=fidelity,
        )

    def _attach_dsml(self, sampler, ids, tools):
        """Mask structural DSML tokens for this sampled request. Off does nothing."""
        if sampler is None or not env_on("QWEN38_DS41_DSML_CONSTRAIN"):
            return
        from .dsml_grammar import DsmlGrammar, normalize_tools, tools_from_prompt

        spec = None
        if tools:
            spec = normalize_tools(tools)
        elif getattr(self.template, "decode", None) is not None:
            spec = tools_from_prompt(self._guard_decode(ids))
        sampler.dsml = DsmlGrammar(spec)
        encode = getattr(self.template, "encode", None)
        if callable(encode):
            sampler.encode = encode

    def _reply_failed(self, generated):
        """True when the reply opens a DSML block the parser does not accept."""
        if not generated:
            return False
        from .dsml_grammar import dsml_block_failed

        text = self._guard_decode(generated)
        if not text:
            return False
        return dsml_block_failed(text)

    def _rewind_reply(self, prompt, sampler, thinking, on_event=None):
        """Return the engine to the request start. A stub truncates; a device prefills again.

        The device prefill gets the same progress callback as the first one.
        Committed state is empty for the whole rebuild, so a callback that does
        not run leaves the stall watchdog with nothing to see.
        """
        hook = getattr(self.engine, "rewind_extension", None)
        # None (the stub) stayed on the prompt. False cannot, so rebuild below.
        if callable(hook) and hook(len(prompt)) is not False:
            self.committed = list(prompt)
            return
        self.reset()
        begin_turn = getattr(self.engine, "begin_turn", None)
        if begin_turn is not None:
            begin_turn(True)
        self.engine.prefill(list(prompt), on_event=on_event)
        self.committed = list(prompt)
        if self.prompt_end:
            prompt_end = getattr(self.engine, "prompt_end", None)
            if callable(prompt_end):
                prompt_end()
        set_sampler = getattr(self.engine, "set_sampler", None)
        if callable(set_sampler):
            set_sampler(sampler)
        fidelity_begin = getattr(self.engine, "fidelity_begin", None)
        if callable(fidelity_begin):
            fidelity_begin(thinking=thinking)

    def _guard_decode(self, ids):
        decode = getattr(self.template, "decode", None)
        if decode is None:
            return ""
        try:
            return decode(list(ids), skip_special_tokens=False)
        except TypeError:
            return decode(list(ids))

    def _guard_markup(self, guard, sampler):
        """True while a tool-call block is open. The sampler wins when it is tracking one."""
        if sampler is not None and getattr(sampler, "greedy_markup", False):
            guard.drop_chunk()
            return bool(getattr(sampler, "in_markup", False))
        hook = getattr(self.engine, "guard_in_markup", None)
        if isinstance(hook, bool) or callable(hook):
            guard.drop_chunk()
            return bool(hook() if callable(hook) else hook)
        return guard.refresh_markup(self._guard_decode)

    def _reuse_or_reset(self, ids):
        """Reuse a prefix. The switch off path is the old full reset.

        A cold session (nothing committed) still resets and does not count as
        a full reset. A rollback that cannot refresh an empty tail resets too.
        """
        from ..tt.session_park import enabled as slots_enabled

        self._clear_stride_flag()
        if slots_enabled():
            return self._reuse_with_slots(ids)
        exact = len(self.committed) if ids[: len(self.committed)] == self.committed else 0
        if not lcp_enabled():
            if not exact:
                self.reset()
            return exact, not exact
        if exact:
            return exact, False
        if not self.committed:
            self.reset()
            return 0, True
        kept = self._rollback_to(common_prefix_len(self.committed, ids))
        if kept and not ids[kept:]:
            # The cut's logits belong to the discarded token. Re-prefill one.
            kept = self._rollback_to(kept - 1)
        if kept:
            self.committed = self.committed[:kept]
            self._count_lcp(session_lcp_rollbacks=1, session_lcp_tokens_kept=kept)
            self._count_stride(kept)
            return kept, False
        self._count_lcp(session_full_resets=1)
        self.reset()
        return 0, True

    def _reuse_with_slots(self, ids):
        """Park the live conversation when the next prompt is a different one.

        A long shared prefix stays on the live sequence and rolls back. A short
        one is parked first, then a parked conversation with a long prefix is
        restored. The restored sequence uses the same tail rule as a live one.
        """
        from ..tt.session_park import park_min

        minimum = park_min()
        exact = len(self.committed) if ids[: len(self.committed)] == self.committed else 0
        if exact:
            return exact, False
        if self.committed and common_prefix_len(self.committed, ids) >= minimum:
            return self._resume_kept(ids, common_prefix_len(self.committed, ids), park_on_miss=True)
        return self._park_and_maybe_restore(ids, minimum)

    def _resume_kept(self, ids, live, *, park_on_miss):
        position_before = getattr(self.engine, "position", None)
        pending_before = getattr(self.engine, "pending", None)
        kept = self._rollback_to(live)
        if kept and not ids[kept:]:
            kept = self._rollback_to(kept - 1)
        if kept:
            self.committed = self.committed[:kept]
            if lcp_enabled():
                self._count_lcp(session_lcp_rollbacks=1, session_lcp_tokens_kept=kept)
            self._count_stride(kept)
            return kept, False
        # A rewind that never moved the drive still dropped a pending token.
        # Put it back so the parked copy matches the committed ids.
        if (
            park_on_miss
            and self.committed
            and getattr(self.engine, "position", None) == position_before
            and pending_before is not None
        ):
            self.engine.pending = pending_before
        if park_on_miss and self.committed and getattr(self.engine, "position", None) == position_before:
            self._park_current(protect=None)
        if lcp_enabled() and self.committed:
            self._count_lcp(session_full_resets=1)
        self.reset()
        return 0, True

    def _park_and_maybe_restore(self, ids, minimum):
        store = self._park_store()
        match = store.best(ids, minimum)
        if self.committed:
            self._park_current(protect=match)
        if match is None:
            if lcp_enabled() and self.committed:
                self._count_lcp(session_full_resets=1)
            self.reset()
            return 0, True
        store.pop(match)
        self._publish_park_bytes()
        try:
            self._drain_session()
            restore = getattr(self.engine, "restore_session", None)
            if not callable(restore):
                raise RuntimeError("session restore is missing")
            restore(match.state)
        except Exception:
            self.poisoned = True
            self.engine.poisoned = True
            raise
        self.committed = list(match.tokens)
        self._count_park(session_restores=1, session_restore_tokens=len(self.committed))
        exact = len(self.committed) if ids[: len(self.committed)] == self.committed else 0
        if exact:
            return exact, False
        kept = self._rollback_to(common_prefix_len(self.committed, ids))
        if kept and not ids[kept:]:
            kept = self._rollback_to(kept - 1)
        if kept:
            self.committed = self.committed[:kept]
            if lcp_enabled():
                self._count_lcp(session_lcp_rollbacks=1, session_lcp_tokens_kept=kept)
            self._count_stride(kept)
            return kept, False
        self._repark_snapshot(match)
        if lcp_enabled():
            self._count_lcp(session_full_resets=1)
        self.reset()
        return 0, True

    def _park_store(self):
        store = getattr(self, "_session_park", None)
        if store is None:
            from ..tt.session_park import SessionPark

            store = SessionPark()
            self._session_park = store
        return store

    def _drain_session(self):
        engine = self.engine
        trace = getattr(engine, "trace", None)
        if not callable(getattr(trace, "drain_inflight", None)):
            trace = getattr(getattr(engine, "base", None), "trace", None)
        drain = getattr(trace, "drain_inflight", None)
        if callable(drain):
            drain()

    def _park_current(self, protect):
        if not self.committed:
            return False
        self._drain_session()
        capture = getattr(self.engine, "capture_session", None)
        if not callable(capture):
            note_counter_error("session_park")
            return False
        try:
            state = capture()
        except Exception:
            note_counter_error("session_park")
            return False
        if not isinstance(state, dict):
            return False
        nbytes = int(state.get("nbytes", 0)) + 8 * len(self.committed)
        stored = self._park_store().park(self.committed, state, nbytes, protect=protect)
        self._publish_park_bytes()
        if stored:
            self._count_park(session_parks=1)
        return stored

    def _repark_snapshot(self, match):
        stored = self._park_store().park(match.tokens, match.state, match.nbytes)
        self._publish_park_bytes()
        if stored:
            self._count_park(session_parks=1)
        return stored

    def _publish_park_bytes(self):
        store = getattr(self, "_session_park", None)
        total = 0 if store is None else int(store.nbytes)
        try:
            COUNTERS.session_park_bytes = total
        except Exception:
            note_counter_error("session_park")

    def _count_park(self, **fields):
        try:
            COUNTERS.add(**fields)
        except Exception:
            note_counter_error("session_park")

    def _rollback_to(self, keep):
        rollback = getattr(self.engine, "rollback", None)
        if keep <= 0 or rollback is None:
            return 0
        try:
            kept = int(rollback(keep))
        except Exception:
            self.poisoned = True
            self.engine.poisoned = True
            raise
        if kept <= 0 or kept > keep:
            return 0
        return kept

    def _count_lcp(self, **fields):
        try:
            COUNTERS.add(**fields)
        except Exception:
            note_counter_error("session_lcp")

    def _clear_stride_flag(self):
        """A stride resume counts once, on the request that landed it."""
        engine = self.engine
        for owner in (engine, getattr(engine, "base", None)):
            if owner is not None and getattr(owner, "_stride_resumes", None):
                owner._stride_resumes = 0

    def _count_stride(self, kept):
        """Count a resume that restored a stride copy. A full reset does not.

        The flag is set on the engine that rolled back. A speculative engine
        leaves it on the base. The tokens are the final kept length, which is
        the reused prefix when the new prompt still has a suffix.
        """
        from ..tt.session_lcp import stride_tokens

        if stride_tokens() <= 0 or int(kept) <= 0:
            return
        engine = self.engine
        owner = None
        for candidate in (engine, getattr(engine, "base", None)):
            if candidate is None:
                continue
            if int(getattr(candidate, "_stride_resumes", 0) or 0) > 0:
                owner = candidate
                break
        if owner is None:
            return
        try:
            COUNTERS.add(session_lcp_stride_resumes=1, session_lcp_stride_tokens=int(kept))
            owner._stride_resumes = 0
        except Exception:
            note_counter_error("session_lcp")

    def _note_prefix(self):
        from ..tt.session_park import enabled as slots_enabled

        if not lcp_enabled() and not slots_enabled():
            return
        note = getattr(self.engine, "note_prefix", None)
        if note is None:
            return
        try:
            note(len(self.committed))
        except Exception:
            note_counter_error("session_lcp")

    def _tail_has_opener(self, token_ids, opener_ids):
        """True when ``token_ids`` already contains the calls opener."""
        if not token_ids:
            return False
        from .protocol import CALLS_START

        text = self._guard_decode(token_ids)
        if text and CALLS_START in text:
            return True
        needle = list(opener_ids)
        width = len(needle)
        if not width or width > len(token_ids):
            return False
        for start in range(len(token_ids) - width + 1):
            if list(token_ids[start : start + width]) == needle:
                return True
        return False

    def _trim_generated(self, generated, keep, sampler, thinking, on_event=None):
        """Drop ``generated[keep:]`` from the reply and the engine.

        A rollback that cannot land on the kept length rebuilds from that prefix.
        The sampler is replayed so a grammar does not keep the discarded tokens.
        """
        drop = len(generated) - keep
        if drop <= 0:
            return
        if drop > len(self.committed):
            raise RuntimeError("guard loop trim ran past the committed prompt")
        del generated[keep:]
        del self.committed[-drop:]
        kept = list(self.committed)
        if self._rollback_to(len(kept)) != len(kept):
            self._rewind_reply(kept, sampler, thinking, on_event=on_event)
        if sampler is not None:
            sampler.restart_reply()
            for token in generated:
                sampler.emitted(token)

    def _fidelity_snapshot(self):
        snap = getattr(self.engine, "fidelity_snapshot", None)
        if snap is None:
            return None
        try:
            return snap()
        except Exception:
            return None


def _resample_budget():
    """Extra draws after a reply opens a DSML block and does not parse. Off is zero."""
    if not env_on("QWEN38_DS41_DSML_RESAMPLE"):
        return 0
    budget = env_int("QWEN38_DS41_DSML_RESAMPLE_MAX", 2)
    if budget < 0:
        return 0
    return budget


def _loop_latched(engine):
    """True when this turn's repeat check has already latched. A missing flag is not a loop."""
    flag = getattr(engine, "guard_loop_latched", False)
    if callable(flag):
        return bool(flag())
    return bool(flag)


def _zero_guard_counters():
    """This request's guard gauges start at zero so the fidelity delta is the request."""
    try:
        for name in (
            "guard_checks",
            "guard_fires",
            "guard_fire_think_tokens",
            "guard_suppressed_by_loop",
            "guard_act_forced_calls",
            "guard_loop_breaks",
        ):
            setattr(COUNTERS, name, 0)
        COUNTERS.guard_source = 0
        COUNTERS.guard_score_last = 0.0
    except Exception:
        note_counter_error("guard")


def _record_guard(outcome, guard):
    try:
        COUNTERS.add(guard_checks=1)
        COUNTERS.guard_score_last = float(guard.last_score)
        COUNTERS.guard_source = int(guard.last_source)
        if outcome == "fire":
            COUNTERS.add(guard_fires=1, guard_fire_think_tokens=int(guard.tokens))
        elif outcome == "suppress":
            COUNTERS.add(guard_suppressed_by_loop=1)
    except Exception:
        note_counter_error("guard")


def _record_act(**fields):
    try:
        COUNTERS.add(**fields)
    except Exception:
        note_counter_error("guard")


def _request_has_tools(tools, token_ids, template):
    """True when this request offered tools, either as the argument or in the prompt.

    The shared HTTP handler does not pass ``tools`` into ``complete``. The rendered
    prompt still carries the schema block, which is the same text the grammar reads.
    """
    if tools:
        try:
            if len(tools) > 0:
                return True
        except TypeError:
            return True
    decode = getattr(template, "decode", None)
    if not callable(decode) or not token_ids:
        return False
    try:
        text = decode(list(token_ids), skip_special_tokens=False)
    except TypeError:
        try:
            text = decode(list(token_ids))
        except Exception:
            return False
    except Exception:
        return False
    if not isinstance(text, str) or "### Available Tool Schemas" not in text:
        return False
    try:
        from .dsml_grammar import tools_from_prompt

        return bool(tools_from_prompt(text))
    except (ValueError, TypeError):
        return False


DS41Session = DS41ChatSession
