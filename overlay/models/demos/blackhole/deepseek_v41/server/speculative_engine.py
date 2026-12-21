"""Greedy DSpark drafting over the live target's sequence state."""

from __future__ import annotations

import math
import os
import time
from types import SimpleNamespace

from ..tt.fidelity import (
    CLOSE_TOKEN,
    COUNTERS,
    EscalationPolicy,
    close_rank,
    close_rank_dense,
    close_trigger,
    delta,
    dup_fraction,
    env_float,
    env_int,
    env_on,
    note_counter_error,
    note_dsml,
    stats_enabled,
)
from .prompt_lookup import PromptLookup

NOISE_TOKEN = 128799


def draft_trace_holds(drafts, redraft, width):
    """Raise when one device draft call asks for more rows than the captured trace.

    ``width`` is the draft trace (``QWEN38_DS41_DRAFT_ROWS``, default 5). The
    candidate asks for 4 drafts on that trace. Seven drafts index a row the
    default trace never captured, and the first decode pass fails. A redraft
    is a second call, so it is checked on its own and not added to ``drafts``.
    """
    need = max(int(drafts), int(redraft or 0))
    width = int(width)
    if need > width:
        raise ValueError(f"draft trace width {width} cannot hold a call of {need} drafts")


# One line for the process. Priority and the wait dial are read in the engine constructor.
_FID_PRIORITY_LOGGED = False


def suffix_drafts(context, count, n=8):
    """Copy the newest continuation of the longest n-gram already in ``context``.

    The device block ends at four drafts. On code those four are often all
    accepted, and the tokens after them are sometimes already in the prompt.
    """
    if count <= 0 or len(context) < 3:
        return []
    for length in range(min(n, len(context) - 1), 1, -1):
        needle = context[-length:]
        found = None
        for start in range(len(context) - length - 1, -1, -1):
            if context[start : start + length] == needle:
                found = start + length
                break
        if found is None or found >= len(context):
            continue
        copied = context[found : found + count]
        if copied:
            return list(copied)
    return []


class LiveRowVerifier:
    """Fixed-row trace passes; a short draft list pads rows the caller never commits."""

    def __init__(self, base_engine, rows, short_rows=()):
        self.trace, self.rows = base_engine.trace, rows
        self.sizes = tuple(sorted({*short_rows, rows}))
        self.plan = None

    def rows_for(self, wanted):
        """The smallest captured pass that holds ``wanted`` rows."""
        return next(size for size in self.sizes if size >= wanted)

    def prepare(self, position):
        """Return the captured plan, and its capture cost the first time."""
        self.plan, capture_ms = self.trace.prepare_rows(position)
        return self.plan, capture_ms

    def head(self, normalized):
        return self.plan.draft_logits(normalized)

    def verify(self, token_ids, position, *, candidates=False):
        shown = len(token_ids)
        tokens = list(token_ids) + [NOISE_TOKEN] * (self.rows_for(shown) - shown)
        self.plan = self.trace.step_rows(tokens, position)
        if candidates:
            # A sampled pass, or a positive doubt margin, needs each row's pool.
            # The loop signals use the argmax, so a plain exact pass does not read it.
            pools = self.plan.candidates()[:shown]
            return SimpleNamespace(logits=None, predictions=None, candidates=pools)
        if self.plan.token_rows is not None:
            return SimpleNamespace(logits=None, predictions=self.plan.tokens()[:shown], candidates=None)
        return SimpleNamespace(logits=self.plan.logits()[:shown], predictions=None, candidates=None)

    def taps(self, consumed):
        return self.plan.taps(consumed)

    def commit(self, consumed):
        return self.plan.commit(consumed)


class DSparkDeviceEngine:
    def __init__(
        self,
        base_engine,
        drafter,
        verifier,
        *,
        drafts=5,
        suffix=0,
        redraft=0,
        redraft_min=0.0,
        redraft_last=0.0,
        log_path=None,
        margin=0.0,
        stop_costs=None,
    ):
        if type(drafts) is not int or not 1 <= drafts <= 16:
            raise ValueError("DSpark draft count must be in 1..16")
        if type(suffix) is not int or not 0 <= suffix <= 8:
            raise ValueError("prompt suffix drafts must be in 0..8")
        if type(redraft) is not int or not 0 <= redraft <= 5:
            raise ValueError("redraft count must be in 0..5")
        if not 0.0 <= float(redraft_min) <= 1.0:
            raise ValueError("redraft minimum survival must be in 0..1")
        if not 0.0 <= float(redraft_last) <= 1.0:
            raise ValueError("redraft last-token probability must be in 0..1")
        # ``drafts`` is the first device block. ``redraft`` is a second device run from that
        # block's last token. ``suffix`` is host n-gram rows after both, in the same verify.
        self.base, self.drafter, self.verifier = base_engine, drafter, verifier
        self.device_drafts, self.redraft, self.suffix = drafts, redraft, suffix
        self.redraft_min = float(redraft_min)
        self.redraft_last = float(redraft_last)
        self.drafts = drafts + redraft + suffix
        self.tokens, self.last_suffix, self.last_redraft = [], 0, 0
        self.log_path, self.passes, self.margin = log_path, [], margin
        self.stop_costs = stop_costs
        # A request's sampler (server/sampling.py), or None for greedy. sampling_ready: the plans read candidates.
        self.sampler, self.sampling_ready = None, False
        # Off unless the server was started with --exact-on-doubt or --exact-decode.
        self.exact_on_doubt = False
        self.exact_decode = False
        # 0 leaves the close-margin and low-probability triggers off. The n-gram and the pass jump stay.
        self.exact_margin = 0.0
        self.exact_top_prob = 0.0
        self.exact_ngram = 8
        self.exact_load_seconds = 30.0
        # 6 loads every sliced true pick. 2 keeps only gate-weight ranks 1 and 2.
        self.exact_miss_ranks = 6
        self._exacting = False
        self._exact_bias_installed = False
        # use_exact_bias's restore republishes. It waits until the replayed token has ended.
        self._exact_bias_restore = None
        self._recent = []
        self._pass_lengths = []
        self._jump_seen = False
        # The repeat check latches this for the rest of the turn. The guard reads it.
        self.guard_loop_latched = False
        self.guard_watch = False
        self.guard_want_close = False
        self.guard_last = None
        self._last_exact = None
        # Committed taps let drafter changes replay offline, with no cards.
        self.tap_log = [] if log_path is not None else None
        self.capacity, self.vocab_size = base_engine.capacity, base_engine.vocab_size
        self.mtp = self
        self._seeded, self._latest_taps, self._prefill_taps = False, None, []
        self._prefill_log = None
        self._reply_mark = None
        self._prompt_length, self._rings_sent = 0, False
        # --prompt-end-logits: one file per request's last prompt row.
        self.end_logits_dir = None
        self._end_row, self._end_count = None, 0
        self._stats = dict(
            drafts_proposed=0,
            drafts_accepted=0,
            verifier_passes=0,
            generated_tokens=0,
            draft_seconds=0.0,
            verify_seconds=0.0,
        )
        # Fidelity escalation and sampled replay. Both default off. The env is read
        # here so a test can patch it before the engine exists.
        self._fid_escalated = False
        self._fid_sample_now = False
        self._fid_sample_prior = None
        self._fid_sample_every = env_int("QWEN38_DS41_FID_SAMPLE_EVERY", 0)
        self._fid_sample_ranks = env_int("QWEN38_DS41_FID_SAMPLE_RANKS", 6)
        self._fid_esc_ranks = env_int("QWEN38_DS41_FID_ESC_RANKS", 6)
        self._fid_load_seconds = env_float("QWEN38_DS41_FID_ESC_LOAD_S", 1.0)
        self._fid_policy = EscalationPolicy() if env_on("QWEN38_DS41_FID_ESCALATE") else None
        # Close-rank escalation. ``count`` uses the count window and does not read the head.
        self._fid_trigger = close_trigger()
        self._fid_close_rank = env_int("QWEN38_DS41_FID_ESC_CLOSE_RANK", 3)
        self._fid_loop_dup = env_float("QWEN38_DS41_FID_ESC_LOOP_DUP", 0.5)
        self._fid_thinking_open = False
        self._fid_close_now = False
        self._fid_close_armed = False
        self._fid_close_prior = None
        if self._fid_trigger in ("close", "both"):
            drive = getattr(base_engine, "drive", None)
            # The greedy scan keeps one argmax per core. Rank ≤ 3 needs the top-8
            # pool, which is allocated only when this is set before the trace is captured.
            if drive is not None and not getattr(drive, "device_token_top", False):
                drive.device_token_top = True
        self.base.tap_observer = self._observe_taps

        # During escalation an override takes precedence over the environment.
        self._fid_wait_ms = env_float("QWEN38_DS41_FID_WAIT_MS", 0.0)
        self._fid_wait_override = None
        priority = env_on("QWEN38_DS41_FID_PRIORITY")
        global _FID_PRIORITY_LOGGED
        if (priority or self._fid_wait_ms > 0) and not _FID_PRIORITY_LOGGED:
            _FID_PRIORITY_LOGGED = True
            min_gate = env_float("QWEN38_DS41_FID_MIN_GATE", 0.25)
            print(
                '{"event": "fid_priority", "min_gate": %s, "wait_ms": %s}' % (min_gate, self._fid_wait_ms),
                flush=True,
            )

    @property
    def poisoned(self):
        return self.base.poisoned

    @poisoned.setter
    def poisoned(self, value):
        self.base.poisoned = value

    @property
    def logical_position(self):
        return self.base.logical_position

    @property
    def device_options(self):
        options = dict(
            getattr(self.base, "device_options", {}),
            mtp=True,
            mtp_drafts=self.device_drafts,
            mtp_redraft=self.redraft,
            mtp_suffix=self.suffix,
        )
        options["exact_on_doubt"] = bool(self.exact_on_doubt)
        options["exact_decode"] = bool(self.exact_decode)
        options["exact_miss_ranks"] = int(self.exact_miss_ranks)
        return options

    def summary(self):
        proposed = self._stats["drafts_proposed"]
        result = dict(
            self._stats,
            drafts=self.drafts,
            acceptance_rate=self._stats["drafts_accepted"] / proposed if proposed else None,
        )
        for name in ("device_experts", "device_head"):
            backend = getattr(self.drafter, name, None)
            if backend is not None:
                result[name] = backend.summary()
        return result

    def begin_turn(self, cold):
        self.base.begin_turn(cold)
        self.guard_loop_latched = False
        self.guard_watch = False
        self.guard_want_close = False
        self.guard_last = None

    def note_prefix(self, position):
        note = getattr(self.base, "note_prefix", None)
        if note is not None:
            note(position)

    def rollback(self, keep):
        """Rewind the target, then drop draft state for the discarded suffix.

        Draft rings are not restored. The next prefill reseeds them. A target
        that cannot rewind returns 0 and the session resets both engines.
        """
        rollback = getattr(self.base, "rollback", None)
        if rollback is None:
            return 0
        kept = int(rollback(keep))
        if kept <= 0:
            return 0
        if kept > len(self.tokens):
            self.poisoned = True
            self.base.poisoned = True
            raise RuntimeError("rollback kept more tokens than the draft engine recorded")
        self.tokens = self.tokens[:kept]
        self._forget_drafts()
        self._lookup_invalidate()
        return kept

    def _forget_drafts(self):
        """Drop draft rings and the draft queue. The next prefill reseeds them."""
        self.drafter.reset()
        self._seeded = False
        self._latest_taps = None
        self._prefill_taps = []
        self._rings_sent = False
        self._recent, self._pass_lengths, self._last_exact = [], [], None
        self._jump_seen = False
        self.last_suffix = 0
        self.last_redraft = 0
        device = getattr(self.drafter, "device", None)
        if device is not None:
            device.queued = []
        self._clear_draft_handoff()

    def resync_draft(self):
        """The session injected tokens with prefill. Drop a handoff for the old position.

        The step path already committed those taps through the observer. The
        row-prefill path has no per-token taps; the next draft still uses the
        target's new position. The counter is the live signal that this happened.
        """
        self._clear_draft_handoff()
        self._note_draft_resync()

    def rewind_extension(self, length):
        """Drop the reply and stay on the prompt. False makes the session rebuild.

        The prompt mark is the prediction from the request's first prefill.
        Without saved prompt taps the draft rings cannot be put back, so this
        returns False and the session prefills again. A stub returns None.
        """
        mark = getattr(self, "_reply_mark", None)
        if not isinstance(mark, dict) or int(mark.get("length", -1)) != int(length):
            return False
        if mark.get("prediction") is None or self._prefill_log is None:
            return False
        try:
            kept = int(self.rollback(int(length)))
        except Exception:
            return False
        if kept != int(length):
            return False
        self.base.prediction = mark["prediction"]
        self.base.pending = mark.get("pending")
        if not self._reseed_prompt_drafts():
            return False
        return True

    def _reseed_prompt_drafts(self):
        """Restore draft rings from the prompt taps. False when those taps were not saved."""
        log = getattr(self, "_prefill_log", None)
        if log is None:
            return False
        taps = log[1]
        self.drafter.prefill(taps)
        self._latest_taps = taps[:, -1:]
        self._prompt_length = int(taps.shape[1])
        self._seeded = True
        self._rings_sent = False
        self._prefill_taps = []
        return True

    def _note_draft_resync(self):
        if not stats_enabled():
            return
        try:
            COUNTERS.add(draft_position_resyncs=1)
        except Exception:
            note_counter_error("draft_position_resyncs")

    def _note_zero_proposals(self):
        if not stats_enabled():
            return
        try:
            COUNTERS.add(draft_proposals_zero_passes=1)
        except Exception:
            note_counter_error("draft_proposals_zero_passes")

    def _legal_injected(self, token):
        """Keep a prefill prediction that the open grammar accepts. Otherwise force the tag.

        The pending-none path is the device argmax. It never calls the sampler.
        Feeding that argmax into an open calls block fails the grammar for the
        rest of the reply, and every later token is then unconstrained prose.
        """
        sampler = self.sampler
        grammar = None if sampler is None else getattr(sampler, "dsml", None)
        if grammar is None or not grammar.constraining():
            return token
        note_dsml(dsml_constrained_tokens=1)
        if grammar.allows(sampler._piece(token)):
            return token
        forced = sampler._forced_id(grammar)
        if forced is None:
            return token
        self.base.pending = forced
        self.base.prediction = forced
        return forced

    def capture_session(self):
        """Target snapshot plus the committed token list. Draft rings are not copied."""
        capture = getattr(self.base, "capture_session", None)
        if not callable(capture):
            return None
        base = capture()
        if base is None:
            return None
        return {"base": base, "tokens": list(self.tokens), "nbytes": int(base.get("nbytes", 0))}

    def restore_session(self, saved):
        restore = getattr(self.base, "restore_session", None)
        if not callable(restore):
            raise RuntimeError("session restore is missing")
        restore(saved["base"])
        self.tokens = list(saved["tokens"])
        self._forget_drafts()
        self._lookup_invalidate()

    def guard_hidden_row(self):
        """Host list of the final normalized state, if a probe already stored one.

        Serving reduces the head to an argmax or the top-8 pool. It does not copy
        the pre-head normalized hidden back to the host, and ``plan.taps()`` is
        the draft stream rather than that state. A device tensor is not read.
        """
        plan = getattr(getattr(self, "verifier", None), "plan", None)
        store = getattr(plan, "store", None)
        row = store.get("probe_final_normalized") if isinstance(store, dict) else None
        if not isinstance(row, (list, tuple)) or not row:
            return None
        values = []
        for value in row:
            if isinstance(value, bool):
                return None
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                return None
        return values

    def _guard_note_close(self, result, consumed=None):
        """Remember the best close signal on the committed rows. Pools are free; a readback is not.

        ``consumed`` drops rejected draft rows. A close token on a row that was
        not committed is not this think moving toward ``</think>``.
        """
        from .runaway_guard import committed_verify, note_from_verify

        want = bool(self.guard_want_close)
        self.guard_want_close = False
        if not self.guard_watch and not want:
            return
        if consumed is not None:
            result = committed_verify(result, consumed)
        try:
            self.guard_last = note_from_verify(
                result,
                want=want,
                read_pool=lambda: self._fid_read_close_pool(self._fid_result_rows(result)),
            )
        except Exception:
            note_counter_error("guard")
            self.guard_last = None

    def set_sampler(self, sampler):
        """Sample the verified rows of the next requests with ``sampler``; None returns to greedy."""
        if sampler is not None and not self.sampling_ready:
            raise ValueError("this server was started without the candidate scan (--sampling off)")
        self.sampler = sampler
        if os.environ.get("QWEN38_DS41_DEVICE_MARKOV") == "1":
            self.drafter._sampled_request = sampler is not None

    def _observe_taps(self, taps, position):
        self._latest_taps = taps
        if self._seeded:
            # Before the rings go to the cards, the host window still holds them.
            self.drafter.commit(taps, position, host=not self._rings_sent)
        else:
            self._prefill_taps.append(taps)

    def _flush_token_end(self):
        plan = getattr(self.verifier, "plan", None)
        flush = getattr(plan, "flush_pending_rows", None)
        if flush is not None:
            flush()
        # Route booking lands after the pass is logged. Put the count on that pass.
        subs = getattr(plan, "_last_route_subs", None) if plan is not None else None
        if subs is not None and self.passes:
            self.passes[-1]["substitutions"] = subs
            plan._last_route_subs = None

    def _fid_pager(self):
        plan = getattr(getattr(self, "verifier", None), "plan", None)
        if plan is None:
            return None
        return getattr(plan, "pager", None)

    def _fid_log(self, state, **fields):
        import json

        print(json.dumps(dict(event="fid_escalate", state=state, **fields)), flush=True)

    def fidelity_begin(self, thinking=False):
        """Clear escalation for one request. An open window reverts first."""
        self._fid_thinking_open = bool(thinking)
        if self._fid_escalated:
            self._fid_revert(False, None)
        if self._fid_policy is not None:
            self._fid_policy.begin(thinking)

    def fidelity_tick(self, thinking_open, reasoning_tokens):
        """Open or close a window from this request's reasoning count."""
        self._fid_thinking_open = bool(thinking_open)
        # ``close`` replaces the token-count window. ``both`` keeps it.
        if self._fid_trigger == "close":
            return None
        policy = self._fid_policy
        if policy is None:
            return None
        action = policy.update(
            thinking_open, reasoning_tokens, self.tokens[-256:], time.perf_counter()
        )
        if action == "open":
            self._fid_open(reasoning_tokens)
        elif action == "close":
            self._fid_revert(policy.closed_by_thinking, reasoning_tokens)
        return action

    def _fid_open(self, reasoning_tokens):
        self._fid_escalated = True
        trace = getattr(self.base, "trace", None)
        if trace is not None:
            trace.exact_active = True
        pager = self._fid_pager()
        if pager is not None:
            pager.fid_force_priority = env_on("QWEN38_DS41_FID_ESC_PRIORITY", True)
        # The wait override is read by the priority pass. Set it even when that
        # attribute is not created until the priority flag is merged.
        self._fid_wait_override = env_float("QWEN38_DS41_FID_ESC_WAIT_MS", 8.0)
        if stats_enabled():
            COUNTERS.add(esc_windows=1)
        policy = self._fid_policy
        self._fid_log(
            "open",
            windows=0 if policy is None else policy.windows,
            reasoning_tokens=int(reasoning_tokens),
            ranks=int(self._fid_esc_ranks),
            wait_ms=self._fid_wait_override,
        )

    def _fid_revert(self, thinking_closed, reasoning_tokens):
        if not self._fid_escalated:
            return
        trace = getattr(self.base, "trace", None)
        if trace is not None:
            trace.exact_active = bool(self.exact_on_doubt or self.exact_decode)
        pager = self._fid_pager()
        if pager is not None:
            pager.fid_force_priority = False
        self._fid_wait_override = None
        self._fid_escalated = False
        if thinking_closed and stats_enabled():
            COUNTERS.add(esc_closed=1)
        policy = self._fid_policy
        self._fid_log(
            "close",
            windows=0 if policy is None else policy.windows,
            reasoning_tokens=None if reasoning_tokens is None else int(reasoning_tokens),
            seconds_used=None if policy is None else policy.seconds_used,
            thinking_closed=bool(thinking_closed),
        )

    def _fid_arm_sample(self):
        """Mark this pass for an exact replay before its slice verify snapshots."""
        every = self._fid_sample_every
        if every <= 0:
            return
        if (self._stats["verifier_passes"] + 1) % every != 0:
            return
        self._fid_sample_now = True
        trace = getattr(self.base, "trace", None)
        if trace is None:
            self._fid_sample_prior = None
            return
        self._fid_sample_prior = bool(getattr(trace, "exact_active", False))
        trace.exact_active = True

    def _fid_restore_sample_trace(self):
        if not self._fid_sample_now:
            return
        if self._fid_escalated or self.exact_on_doubt or self.exact_decode:
            return
        trace = getattr(self.base, "trace", None)
        if trace is not None and self._fid_sample_prior is not None:
            trace.exact_active = self._fid_sample_prior

    def _fid_close_ready(self):
        """True when this pass may replay because ``</think>`` is near the top."""
        if self._fid_trigger not in ("close", "both"):
            return False
        if not self._fid_thinking_open:
            return False
        if dup_fraction(self.tokens[-256:]) > self._fid_loop_dup:
            return False
        return True

    def _fid_arm_close(self):
        """Snapshot the compressed-pair prior before a pass we might replay.

        The rank is known only after verify, and that pass overwrites the prior.
        Arming on every reasoning pass that is not a loop is what makes the redo
        restore the same row as a replay inside a window. A pass that does not
        trigger drops the snapshot in ``_fid_release_close``.
        """
        self._fid_close_now = False
        self._fid_close_armed = False
        self._fid_close_prior = None
        if not self._fid_close_ready():
            return
        trace = getattr(self.base, "trace", None)
        if trace is None or getattr(trace, "exact_active", False):
            return
        self._fid_close_prior = bool(trace.exact_active)
        trace.exact_active = True
        self._fid_close_armed = True

    def _fid_release_close(self):
        """Drop an unused pair snapshot and put the trace flag back."""
        if getattr(self, "_fid_close_armed", False):
            plan = getattr(getattr(self, "verifier", None), "plan", None)
            if plan is not None and getattr(plan, "_pair_prior", None) is not None:
                plan._pair_prior = None
            trace = getattr(getattr(self, "base", None), "trace", None)
            if trace is not None and self._fid_close_prior is not None:
                trace.exact_active = self._fid_close_prior
        self._fid_close_armed = False
        self._fid_close_prior = None
        self._fid_close_now = False

    def _fid_result_rows(self, result):
        logits = getattr(result, "logits", None)
        if logits is not None:
            shape = getattr(logits, "shape", None)
            return int(shape[0]) if shape is not None else len(logits)
        predictions = getattr(result, "predictions", None)
        if predictions:
            return len(predictions)
        pools = getattr(result, "candidates", None)
        if pools:
            return len(pools)
        return 0

    def _fid_read_close_pool(self, limit):
        """Read the candidate pool already produced by this verify, if it exists.

        The host readback is the same one sampling uses, about 7 ms. It runs only
        when the verify result has neither logits nor a pool. A greedy token scan
        without the top-8 buffer cannot answer rank 2 or 3; that call would raise,
        so it is skipped.
        """
        plan = getattr(getattr(self, "verifier", None), "plan", None)
        if plan is None or not hasattr(plan, "candidates"):
            return None
        if getattr(plan, "token_rows", None) is not None and getattr(plan, "token_top", None) is None:
            return None
        try:
            pools = plan.candidates()
        except Exception:
            note_counter_error("close_rank")
            return None
        if not pools:
            return None
        return pools[:limit] if limit is not None else pools

    def _fid_row_rank(self, result, extra, row):
        logits = getattr(result, "logits", None)
        if logits is not None:
            return close_rank_dense(logits[row], CLOSE_TOKEN)
        pools = getattr(result, "candidates", None)
        if pools and row < len(pools):
            values, ids = pools[row]
            return close_rank(values, ids, CLOSE_TOKEN)
        if extra and row < len(extra):
            # Per-core top-8. Every global rank ≤ 8 is in the union, so that
            # rank is exact. Above 8 a better token may be missing.
            values, ids = extra[row]
            return close_rank(values, ids, CLOSE_TOKEN)
        predictions = getattr(result, "predictions", None)
        if predictions and row < len(predictions) and int(predictions[row]) == CLOSE_TOKEN:
            return 1
        return None

    def _fid_close_hits(self, result):
        """Rows whose served head ranks ``</think>`` at or above the threshold."""
        if not self._fid_close_ready():
            return []
        try:
            limit = self._fid_result_rows(result)
            extra = None
            if getattr(result, "logits", None) is None and not getattr(result, "candidates", None):
                extra = self._fid_read_close_pool(limit)
            hits = []
            threshold = self._fid_close_rank
            for row in range(limit):
                rank = self._fid_row_rank(result, extra, row)
                if rank is not None and rank <= threshold:
                    hits.append((row, rank))
            return hits
        except Exception:
            note_counter_error("close_rank")
            return []

    def _fid_head_ids(self, result):
        """One argmax id per row from predictions, a pool, or full logits."""
        found = self._argmax_ids(result)
        if found:
            return found
        logits = getattr(result, "logits", None)
        if logits is None:
            return []
        ids = []
        width = int(logits.shape[0]) if getattr(logits, "shape", None) is not None else len(logits)
        for row in range(width):
            scores = logits[row]
            if hasattr(scores, "detach"):
                scores = scores.detach()
            if hasattr(scores, "tolist"):
                scores = scores.tolist()
            best_at, best = None, None
            for index, value in enumerate(scores):
                value = float(value)
                if value != value:
                    continue
                if best is None or value > best or (value == best and index < best_at):
                    best_at, best = index, value
            ids.append(best_at)
        return ids

    def _fid_note_close(self, position, hits, served_ids, result):
        """Count and log each near-close row after the exact replay has replaced it."""
        import json

        exact_ids = self._fid_head_ids(result)
        served_ids = served_ids or []
        for row, rank in hits:
            served = served_ids[row] if row < len(served_ids) else None
            exact = exact_ids[row] if row < len(exact_ids) else None
            flip = exact == CLOSE_TOKEN and served != CLOSE_TOKEN
            served_close = served == CLOSE_TOKEN
            if stats_enabled():
                COUNTERS.add(
                    esc_close_triggers=1,
                    esc_close_flips=int(flip),
                    esc_close_served_closes=int(served_close),
                )
            print(
                json.dumps(
                    {
                        "event": "fid_close_trigger",
                        "position": int(position) + int(row),
                        "row": int(row),
                        "rank": int(rank),
                        "served": None if served is None else int(served),
                        "exact": None if exact is None else int(exact),
                    }
                ),
                flush=True,
            )

    def reset(self):
        if getattr(self, "_fid_escalated", False):
            self._fid_revert(False, None)
        self._fid_sample_now = False
        self._fid_thinking_open = False
        self._fid_release_close()
        policy = getattr(self, "_fid_policy", None)
        if policy is not None:
            policy.begin(False)
        self._flush_token_end()
        self.base.reset()
        self.drafter.reset()
        self._seeded, self._latest_taps, self._prefill_taps = False, None, []
        self._rings_sent = False
        self._reply_mark = None
        self._recent, self._pass_lengths, self._last_exact = [], [], None
        self._jump_seen = False
        self.guard_loop_latched = False
        self.guard_watch = False
        self.guard_want_close = False
        self.guard_last = None
        self.tokens, self.last_suffix, self.last_redraft = [], 0, 0
        self._lookup_invalidate()
        if getattr(self.drafter, "device", None) is not None:
            self.drafter.device.queued = []
        self._clear_draft_handoff()

    def _clear_draft_handoff(self):
        """Drop a queued next-draft write. A host drafter has nothing to drop."""
        device = getattr(getattr(self, "drafter", None), "device", None)
        clear = getattr(device, "clear_handoff", None) if device is not None else None
        if callable(clear):
            clear()

    def _arm_draft_handoff(self, output, consumed, verify_position):
        """Publish this pass's decision and queue the next draft's inputs.

        The switch off, and a host drafter, return without touching the device.
        """
        from ..tt.draft_handoff import arm_next_draft, enabled

        device = getattr(self.drafter, "device", None)
        if device is None or not enabled():
            return "off"
        drafter = self.drafter
        table = getattr(drafter, "embedding_table", None)
        model = getattr(drafter, "model", None)
        mtp = getattr(model, "mtp", None) if model is not None else None
        freqs = mtp[-1].attn.freqs_cis if mtp else None
        args = getattr(drafter, "args", None)
        noise = getattr(args, "dspark_noise_token_id", None) if args is not None else None
        return arm_next_draft(
            device,
            self.sampler,
            output,
            int(consumed),
            int(output[-1]),
            int(verify_position),
            int(self.base.position) - 1,
            table,
            freqs,
            noise,
        )

    def prefill(self, token_ids, on_event=None):
        import torch

        seeded_before = self._seeded
        self._clear_draft_handoff()
        self._flush_token_end()
        if self.end_logits_dir is not None:
            self._prefill_recording(token_ids, on_event)
        else:
            self.base.prefill(token_ids, on_event=on_event)
        self.tokens.extend(token_ids)
        if getattr(self.base.trace, "prefill_rows", None) is not None:
            # The passes wrote every prompt row into the draft rings on the cards.
            # A later injection must not wipe the taps the step path just stored.
            self._seeded, self._rings_sent = True, True
            if not seeded_before:
                self._latest_taps = ()
            if len(token_ids) >= self.base.drive.model.config.window_size:
                # Rows a later draft would still commit have left the window.
                self.drafter.device.queued = []
        elif not seeded_before and self._prefill_taps:
            self._prefill_log = (list(token_ids), torch.cat(self._prefill_taps, dim=1))
            self.drafter.prefill(torch.cat(self._prefill_taps, dim=1))
            self._prompt_length = self._prefill_log[1].shape[1]
            self._rings_sent = False
            self._prefill_taps = []
            self._seeded = True
        if not seeded_before:
            self._reply_mark = {
                "length": len(self.tokens),
                "prediction": getattr(self.base, "prediction", None),
                "pending": getattr(self.base, "pending", None),
            }
        if self.verifier is not None and not self.base.blocking_left:
            # Capture belongs to time to first token, like the prompt it follows.
            self.verifier.prepare(self.base.position)

    def _prefill_recording(self, token_ids, on_event):
        """The ordinary prompt passes, noting which row of the prompt plan holds the last prompt row."""
        base, seen = self.base, {}
        chained = getattr(base, "prefill_log", None)

        def log(position, consumed, stats):
            if consumed:
                seen["row"] = consumed - 1
            if chained is not None:
                chained(position, consumed, stats)

        base.prefill_log = log
        try:
            base.prefill(token_ids, on_event=on_event)
        finally:
            base.prefill_log = chained
        plan = getattr(base.trace, "_prefill_plan", None)
        self._end_row = (plan(), seen["row"]) if plan is not None and "row" in seen else None

    def prompt_end(self):
        """After a request's prompt is in KV (session.prompt_end): save its last row's logits."""
        if self.end_logits_dir is not None:
            self._save_end_logits()

    def _save_end_logits(self):
        import json
        from pathlib import Path

        found, self._end_row = self._end_row, None
        if found is None:
            print("PROMPT_END " + json.dumps(dict(position=int(self.base.position), logits=None)), flush=True)
            return
        plan, row = found
        logits = plan.row_logits()[row, : self.vocab_size].float().clone()
        self._end_count += 1
        position = int(self.base.position)
        # Raw little-endian float32 over the vocabulary, so a host without torch can compare two prompts' ends.
        path = Path(self.end_logits_dir) / f"prompt-end-{os.getpid()}-{self._end_count:03d}-{position}.f32"
        logits.numpy().astype("<f4").tofile(path)
        top = logits.topk(32)
        print(
            "PROMPT_END "
            + json.dumps(
                dict(
                    file=str(path),
                    position=position,
                    prediction=self.base.prediction,
                    top_ids=[int(token) for token in top.indices],
                    top_values=[round(float(value), 4) for value in top.values],
                    norm=round(float(logits.norm()), 4),
                )
            ),
            flush=True,
        )

    def decode_next(self):
        return self.decode_batch(1)[0]

    def decode_batch(self, max_tokens, stop_ids=()):
        from ..tt.host_roles import decode_roles_on, decode_window

        if not decode_roles_on():
            return self._decode_batch(max_tokens, stop_ids)
        with decode_window():
            return self._decode_batch(max_tokens, stop_ids)

    def _decode_batch(self, max_tokens, stop_ids=()):
        self.base._room(1)
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("decode batch budget must be positive")
        max_tokens = min(max_tokens, self.capacity - self.logical_position)
        if self.base.pending is None:
            token = self._legal_injected(self.base.decode_next())
            self.tokens.append(token)
            self._stats["generated_tokens"] += 1
            self._note_zero_proposals()
            if self.guard_watch or self.guard_want_close:
                self._guard_note_close(SimpleNamespace(predictions=[token], candidates=None, logits=None))
            return [token]
        if not self._seeded or self._latest_taps is None:
            raise RuntimeError("DSpark decoding requires committed target taps")
        position, seed = self.base.position, self.base.pending
        count = min(self.device_drafts, max_tokens - 1)
        plan, _ = self.verifier.prepare(position)
        if self.drafter.device is not None and not self._rings_sent:
            self.drafter.device.seed_rings(
                [block.attn.window_kv_cache for block in self.drafter.model.mtp], position
            )
            self._rings_sent = True
        attribution = getattr(self, "_device_attribution", None)
        if attribution is not None:
            attribution.begin_pass(self, plan, position, max_tokens=max_tokens)
        started = time.perf_counter()
        lookup_n = 0
        overlap = None
        if os.environ.get("QWEN38_DS41_HOST_PIPE") == "1" and count and self.drafter.device is not None:
            if not getattr(self, "_host_pipe_logged", False):
                print('{"event": "host_pipe", "cq": 1}', flush=True)
                self._host_pipe_logged = True

            def overlap(plan=plan, position=position):
                plan.budget = {}
                plan.prepare_geometry(position, cq_id=1)
                plan.budget["pipe"] = 1
                plan._geometry_budget = dict(plan.budget)
                plan._geometry_ready = (position, False)
                if os.environ.get("QWEN38_DS41_FINISH_PIPE") == "1":
                    self._flush_token_end()

        if (
            os.environ.get("QWEN38_DS41_FINISH_PIPE") == "1"
            and os.environ.get("QWEN38_DS41_HOST_PIPE") == "1"
            and not (count and self.drafter.device is not None)
        ):
            self._flush_token_end()
        try:
            if count and self.drafter.device is not None:
                from ..tt.draft_handoff import begin_draft

                begin_draft(self.drafter.device, self.sampler)
            if os.environ.get("QWEN38_DS41_ENGRAM_HASH_LAST") == "1":
                from ..tt.engram_hash_last import hash_last_hook

                self.drafter._engram_hash_last = hash_last_hook(plan, (seed,), position)
            proposals = (
                self.drafter.draft(
                    seed, self._latest_taps, position - 1, count=count, head=self._head(count), overlap=overlap
                )
                if count
                else []
            )
            self.last_redraft = 0
            more = min(self.redraft, max_tokens - 1 - len(proposals)) if proposals else 0
            confidence = getattr(self.drafter, "last_confidence", None)
            if (
                more
                and self.redraft_min > 0.0
                and self._wave_survival(confidence, len(proposals)) < self.redraft_min
            ):
                more = 0
            # The second draft is seeded with the last token. Its own keep-probability
            # separates the passes that pay for the extra rows; the product does not.
            if (
                more
                and self.redraft_last > 0.0
                and self._last_keep(confidence, len(proposals)) < self.redraft_last
            ):
                more = 0
            if more:
                # The last drafted token sits this many positions past the committed one.
                # A second run from there extends the chain; the verify still sees one list.
                if os.environ.get("QWEN38_DS41_ENGRAM_HASH_LAST") == "1":
                    from ..tt.engram_hash_last import hash_last_hook

                    self.drafter._engram_hash_last = hash_last_hook(plan, (seed, *proposals), position)
                wave = list(getattr(self.drafter, "last_confidence", None) or [])
                alts = list(getattr(self.drafter, "last_alts", None) or [])
                budget = dict(getattr(getattr(self.drafter, "device", None), "last_budget", None) or {})
                redrafted = self.drafter.draft(
                    proposals[-1],
                    self._latest_taps,
                    position - 1 + len(proposals),
                    count=more,
                    head=self._head(more),
                    overlap=None,
                )
                proposals.extend(redrafted)
                self.last_redraft = len(redrafted)
                self.drafter.last_confidence = wave + list(getattr(self.drafter, "last_confidence", None) or [])
                self.drafter.last_alts = alts + list(getattr(self.drafter, "last_alts", None) or [])
                device = getattr(self.drafter, "device", None)
                if device is not None:
                    second = dict(getattr(device, "last_budget", None) or {})
                    merged = {
                        key: budget.get(key, 0.0) + second.get(key, 0.0)
                        for key in ("write_ms", "trace_ms", "read_ms", "overlap_ms")
                        if key in budget or key in second
                    }
                    if os.environ.get("QWEN38_DS41_DEVICE_MARKOV") == "1":
                        for key in ("markov_device_ms", "markov_device_calls"):
                            if key in budget or key in second:
                                merged[key] = budget.get(key, 0) + second.get(key, 0)
                    if budget.get("pipe") or second.get("pipe"):
                        merged["pipe"] = 1
                    if budget.get("handoff") or second.get("handoff"):
                        merged["handoff"] = 1
                        merged["handoff_write_ms"] = float(budget.get("handoff_write_ms", 0.0)) + float(
                            second.get("handoff_write_ms", 0.0)
                        )
                    device.last_budget = merged
            drafted_rows = len(proposals) + 1
            proposals = proposals[: self._rows_backed(proposals) - 1]
            extra = []
            room = max_tokens - 1 - len(proposals)
            if self.suffix and proposals and room > 0:
                extra = suffix_drafts(self.tokens + proposals, min(self.suffix, room))
                proposals.extend(extra)
            self.last_suffix = len(extra)
            # Keep device drafts first. A lookup match fills only the remaining
            # verification rows in the 9-row plan when the 5-row plan is full.
            lookup_n = self._lookup_extend(proposals, max_tokens)
            if getattr(self.drafter, "_engram_hash_last", None) is not None:
                self.drafter._engram_hash_last = None
            drafted = time.perf_counter()
            self._stats["draft_seconds"] += drafted - started
            self._stats["drafts_proposed"] += len(proposals)
            if not proposals:
                self._note_zero_proposals()
            sampler = self.sampler
            checked = [seed, *proposals]
            self._last_exact = None
            # prepare above has already activated zero-stall, so this publish is not undone.
            self._ensure_exact_bias()
            # Token end of the previous pass was flushed in the draft. No token is running,
            # so a hot page can land before this pass reserves it. Budget 0 skips the wait.
            budget = self._fid_wait_override if self._fid_wait_override is not None else self._fid_wait_ms
            if budget > 0:
                pager = getattr(getattr(self.verifier, "plan", None), "pager", None)
                wait = getattr(pager, "fid_wait", None) if pager is not None else None
                if wait is not None:
                    out = wait(budget)

                    if stats_enabled():
                        COUNTERS.add(
                            wait_count=1,
                            wait_ms=out["ms"],
                            wait_pages=out["pages"],
                            wait_timeouts=int(out["timeout"]),
                        )
            # Arm before verify so this pass snapshots the pair the replay restores.
            self._fid_arm_sample()
            self._fid_arm_close()
            # The pool readback is about 7 ms. Loop signals decide from the argmax.
            if sampler is not None or self._exact_reads_candidates():
                result = self.verifier.verify(checked, position, candidates=True)
            else:
                result = self.verifier.verify(checked, position)
            close_hits = self._fid_close_hits(result)
            if close_hits and not (self.exact_on_doubt or self.exact_decode or self._fid_escalated):
                self._fid_close_now = True
            served_ids = self._fid_head_ids(result) if close_hits else None
            if (
                self.exact_on_doubt
                or self.exact_decode
                or self._fid_escalated
                or self._fid_sample_now
                or self._fid_close_now
            ):
                result = self._maybe_exact(position, checked, proposals, result)
            self._fid_restore_sample_trace()
            if close_hits:
                self._fid_note_close(position, close_hits, served_ids, result)
            self._fid_release_close()
            verified = time.perf_counter()
            if sampler is not None:
                # Exact speculative sampling with point-mass drafts: each row draws from the target's distribution, and
                # a draft stays only while it equals its row's draw. Rows past the first mismatch are never drawn.
                # An illegal DSML structural draft is that same mismatch. With no grammar, the check is equality,
                # so this branch does not decode the draft.
                from .sampling import draft_matches

                predictions, gaps = [], []
                for row, pool in enumerate(result.candidates):
                    token = sampler.choose(*pool, earlier=proposals[:row])
                    predictions.append(token)
                    if row == len(proposals):
                        break
                    kept = draft_matches(token, proposals[row], sampler, proposals[:row])
                    gaps.append(0.0 if kept else float("inf"))
                    if not kept or token in stop_ids:
                        break
            elif result.logits is None:
                predictions = result.predictions
                gaps = [0.0 if predictions[row] == draft else float("inf") for row, draft in enumerate(proposals)]
            else:
                logits = result.logits[:, : self.vocab_size].float()
                top = logits.max(dim=-1)
                predictions = top.indices.tolist()
                gaps = [float(top.values[row] - logits[row, candidate]) for row, candidate in enumerate(proposals)]
            output, accepted = [], 0
            for row, candidate in enumerate(proposals):
                # A zero margin is strict greedy. A small margin keeps a draft the
                # target rates within that many logits of its own best token.
                if gaps[row] > self.margin:
                    break
                output.append(candidate)
                accepted += 1
                if candidate in stop_ids:
                    break
            if not output or output[-1] not in stop_ids:
                output.append(predictions[accepted])
            # The draw can disagree with the argmax. Log that on every committed
            # pass. A match does not walk the pool; the gap is only for a mismatch.
            import json

            from ..tt.exact_pass import written_against_argmax

            fallback = None if sampler is not None else predictions
            wrote = written_against_argmax(getattr(result, "candidates", None), output, fallback)
            print("WROTE " + json.dumps(dict(position=int(position), rows=wrote)), flush=True)
            # The last returned token remains pending. The verified seed was
            # already published by the previous call; rejected rows never commit.
            consumed = len(output)
            device = self.drafter.device
            commit_stats = None
            if device is None:
                taps = self.verifier.taps(consumed)
                commit_stats = self.verifier.commit(consumed)
                self.drafter.commit(taps, position)
                self._latest_taps = taps[:, -1:]
                if self.tap_log is not None:
                    self.tap_log.append((position, taps.clone(), [seed, *output]))
            else:
                commit_stats = self.verifier.commit(consumed)
                device.queue(consumed, position)
            # Commit on this tree can leave the token running until the next draft
            # flushes it. The bias publish needs that end to have happened.
            self._finish_exact_bias(abandon=False)
            self.base.position = position + consumed
            self.base.pending = self.base.prediction = output[-1]
            self.tokens.extend(output)
            self._arm_draft_handoff(output, consumed, position)
            if self._fid_escalated and stats_enabled():
                COUNTERS.add(esc_passes=1, esc_tokens=len(output))
            if self.base.drive.next_position != self.base.position:
                raise RuntimeError("DSpark target sequence position drifted")
        except BaseException:
            if getattr(self.drafter, "_engram_hash_last", None) is not None:
                self.drafter._engram_hash_last = None
            try:
                from ..tt.engram_hash_last import cancel_early_lookup

                current = getattr(self.verifier, "plan", None)
                if current is not None and getattr(getattr(current, "drive", None), "_early_engram", None) is not None:
                    cancel_early_lookup(current)
            except BaseException:
                pass
            self._fid_restore_sample_trace()
            self._fid_sample_now = False
            self._fid_release_close()
            try:
                self._finish_exact_bias(abandon=True)
            except BaseException:
                pass
            try:
                self._clear_draft_handoff()
            except BaseException:
                pass
            self.base.poisoned = True
            raise
        finished = time.perf_counter()
        self._stats["verify_seconds"] += verified - drafted
        self._stats["verifier_passes"] += 1
        if stats_enabled():
            try:
                COUNTERS.add(passes=1)
            except Exception:
                note_counter_error("passes")
        self._stats["drafts_accepted"] += accepted
        if lookup_n and stats_enabled():
            device_n = len(proposals) - lookup_n
            kept_lookup = accepted - device_n
            if kept_lookup < 0:
                kept_lookup = 0
            elif kept_lookup > lookup_n:
                kept_lookup = lookup_n
            try:
                COUNTERS.add(
                    lookup_drafts_proposed=lookup_n,
                    lookup_rows_used=lookup_n,
                    lookup_drafts_accepted=kept_lookup,
                )
            except Exception:
                note_counter_error("lookup")
        self._stats["generated_tokens"] += len(output)
        if self.exact_on_doubt or self.exact_decode or self._fid_escalated or self._fid_sample_now:
            self._remember(output)
        self._fid_sample_now = False
        self._log_pass(
            position, proposals, accepted, started, drafted, verified, finished, commit_stats, gaps, drafted_rows
        )
        if attribution is not None:
            attribution.finish_pass(self, self.verifier.plan, started, drafted, verified, finished)
        if self.guard_watch or self.guard_want_close:
            self._guard_note_close(result, consumed=len(output))
        return output

    def _lookup_invalidate(self):
        """Forget the n-gram index. Off does nothing, including when no index was built."""
        if env_on("QWEN38_DS41_LOOKUP_DRAFT") and getattr(self, "_lookup_index", None) is not None:
            self._lookup_index = None

    def _lookup_index_for(self):
        """The committed-token index. A longer session extends it; a shorter one rebuilds."""
        index = getattr(self, "_lookup_index", None)
        count = len(self.tokens)
        if index is None or len(index.tokens) > count:
            index = PromptLookup()
            index.extend(self.tokens)
            self._lookup_index = index
            return index
        if len(index.tokens) < count:
            index.extend(self.tokens[len(index.tokens) :])
        return index

    def _lookup_extend(self, proposals, max_tokens):
        """Append a context continuation into spare verify rows. Returns how many were added.

        The switch off returns before the verifier's plan sizes are read. A hit
        never removes a device draft: a wrong first copied token would otherwise
        throw away a draft the target would have kept.
        """
        if not env_on("QWEN38_DS41_LOOKUP_DRAFT"):
            return 0
        room = max_tokens - 1 - len(proposals)
        if room <= 0:
            return 0
        sizes = getattr(self.verifier, "sizes", None)
        if sizes:
            room = min(room, max(int(size) for size in sizes) - 1 - len(proposals))
        if room <= 0:
            return 0
        copied = self._lookup_index_for().propose(room, proposals)
        if not copied:
            return 0
        proposals.extend(copied)
        return len(copied)

    def _rows_backed(self, proposals):
        """Rows to verify: the captured plan with the most tokens expected per millisecond.

        The head rates each draft given the drafts before it, so the chance of reaching a row is the running
        product. ``stop_costs`` is a pass's milliseconds at one row, then for each row more. A captured plan
        longer than the drafts adds rows and no tokens.
        """
        rows = len(proposals) + 1
        confidence = getattr(self.drafter, "last_confidence", None)
        if self.stop_costs is None or not proposals or not confidence:
            return rows
        first, each = self.stop_costs
        survival = expected = 1.0
        marks = {1: 1.0}
        for size in range(2, rows + 1):
            if size - 2 >= len(confidence):
                break
            survival /= 1.0 + math.exp(-float(confidence[size - 2]))
            expected += survival
            marks[size] = expected
        ceiling = marks[max(marks)]
        best, chosen = -1.0, rows
        for size in self.verifier.sizes:
            tokens = marks[size] if size in marks else ceiling if size > max(marks) else None
            if tokens is None:
                continue
            rate = tokens / (first + each * (size - 1))
            if rate > best:
                best, chosen = rate, size
        return chosen

    def _wave_survival(self, confidence, count):
        """Chance the first ``count`` drafts are all kept, from the head's logits."""
        if not confidence or len(confidence) < count or count < 1:
            return 0.0
        survival = 1.0
        for index in range(count):
            survival /= 1.0 + math.exp(-float(confidence[index]))
        return survival

    def _last_keep(self, confidence, count):
        """Chance the last of the first ``count`` drafts is kept, on its own."""
        if not confidence or len(confidence) < count or count < 1:
            return 0.0
        return 1.0 / (1.0 + math.exp(-float(confidence[count - 1])))

    def _ensure_exact_bias(self):
        """Publish epsilon 0 for the process. Only after zero-stall has activated, and only once."""
        if not self.exact_decode or self._exact_bias_installed:
            return
        from ..tt.serving_bias import use_exact_bias

        use_exact_bias(getattr(self.base, "drive", None))
        self._exact_bias_installed = True

    def _finish_exact_bias(self, *, abandon):
        """Republish the saved bias once no token is running.

        A replay leaves the token running until commit. On this tree commit can
        leave it running too: the route pipe books the pass on the next draft.
        Restoring before that end asks for a publication permit the segment still
        holds. Flush the deferred end first. On the failure path the token is
        abandoned instead, which is what lets the server close.
        """
        restore = self._exact_bias_restore
        self._exact_bias_restore = None
        if restore is None:
            return
        plan = getattr(self.verifier, "plan", None)
        if abandon:
            pager = getattr(plan, "pager", None)
            if pager is not None and getattr(pager, "_running", False):
                try:
                    pager.abandon_token()
                except RuntimeError:
                    return
        else:
            flush = getattr(plan, "flush_pending_rows", None)
            if flush is not None:
                flush()
        restore()

    def _remember(self, output):
        self._recent.extend(int(token) for token in output)
        if len(self._recent) > 128:
            del self._recent[:-128]
        self._pass_lengths.append(len(output))
        if len(self._pass_lengths) > 8:
            del self._pass_lengths[:-8]

    def _pools(self, result):
        pools = getattr(result, "candidates", None)
        if not pools:
            return []
        converted = []
        for values, ids in pools:
            converted.append(([float(value) for value in values], [int(token) for token in ids]))
        return converted

    def _top_ids(self, result, pools):
        if pools:
            tops = []
            for values, ids in pools:
                if not values:
                    tops.append(None)
                    continue
                tops.append(ids[max(range(len(values)), key=values.__getitem__)])
            return tops
        predictions = getattr(result, "predictions", None)
        if not predictions:
            return []
        return [int(token) for token in predictions]

    def _argmax_ids(self, result):
        """One id per row, without walking the pool into Python floats."""
        predictions = getattr(result, "predictions", None)
        if predictions:
            return [int(token) for token in predictions]
        pools = getattr(result, "candidates", None) or []
        tops = []
        for values, ids in pools:
            if values is None or len(values) == 0:
                tops.append(None)
                continue
            argmax = getattr(values, "argmax", None)
            if argmax is not None:
                tops.append(int(ids[int(argmax())]))
            else:
                tops.append(int(ids[max(range(len(values)), key=lambda i: values[i])]))
        return tops

    def _loop_only(self):
        """The n-gram and the jump decide from the argmax. Doubt is off."""
        return self.exact_margin <= 0 and self.exact_top_prob <= 0

    def _exact_reads_candidates(self):
        """True when doubt needs each row's pool. The n-gram and the jump do not."""
        if not (self.exact_on_doubt or self.exact_decode):
            return False
        return self.exact_margin > 0 or self.exact_top_prob > 0

    def _exact_reason(self, proposals, result):
        from ..tt.exact_pass import doubt_rows, exact_reason, jump_confirms, leading_accept, ngram_repeat, pass_jump

        # A count window wins, then a near-close, then a sampled pass. Doubt joins on.
        if self._fid_escalated:
            fid = "escalate"
        elif self._fid_close_now:
            fid = "close"
        elif self._fid_sample_now:
            fid = "sample"
        else:
            fid = None
        if fid and not (self.exact_on_doubt or self.exact_decode):
            return fid
        # float() across a sampled pool is several milliseconds, and these triggers do not read it.
        if self._loop_only():
            pools, tops = [], self._argmax_ids(result)
        else:
            pools = self._pools(result)
            tops = self._top_ids(result, pools)
        count = leading_accept(tops, proposals) + 1 if tops else 1
        doubt = ngram = jump = False
        if self.exact_on_doubt:
            if pools:
                doubt = bool(doubt_rows(pools, self.exact_margin, self.exact_top_prob, count))
            prospective = [token for token in tops[:count] if token is not None]
            ngram = ngram_repeat([*self._recent, *prospective], self.exact_ngram)
            jump = pass_jump(self._pass_lengths, count)
            # Sticky for this reply, including a jump that does not redo yet.
            seen = self._jump_seen
            self._jump_seen = seen or bool(jump)
            jump = jump_confirms(jump, seen)
            # Confirmed jump, or an n-gram that already repeated. Stays set for this turn.
            if ngram or jump:
                self.guard_loop_latched = True
        reason = exact_reason(exact_decode=self.exact_decode, doubt=doubt, ngram=ngram, jump=jump)
        if fid and reason:
            return fid + "+" + reason
        if fid:
            return fid
        return reason

    def _note_exact(self, payload):
        import json

        print("EXACT_PASS " + json.dumps(payload), flush=True)
        self._last_exact = dict(
            exact_reason=payload["reason"],
            exact_replayed=payload["replayed"],
            exact_loaded=payload["loaded"],
            exact_left=payload["left"],
            exact_ms=payload["ms"],
            exact_skipped=payload.get("skipped"),
            exact_rows=payload.get("rows"),
        )

    def _maybe_exact(self, position, tokens, proposals, result):
        """Replay this pass on the true experts when the decision is uncertain or every pass is exact."""
        if self._exacting:
            return result
        reason = self._exact_reason(proposals, result)
        if not reason:
            return result
        from ..tt.exact_pass import doubt_rows, experts_to_load, jump_start_rows, leading_accept, slice_confidence
        from ..tt.serving_bias import bias_needs_exact

        plan = getattr(self.verifier, "plan", None)
        # The route pipe has not booked this pass yet. The miss list is that book.
        if plan is not None:
            book = getattr(plan, "book_deferred_routes", None)
            if book is not None:
                book()
        if self._loop_only():
            pools = []
        else:
            pools = self._pools(result)
        # The slice argmax, before the replay replaces this result.
        pre_tops = self._top_ids(result, pools) if pools else []
        limit = len(tokens)
        # A pure jump starts at the first accepted row. Doubt and n-gram still load every emitted row.
        # Escalation and a sampled replay load only the rows this pass will commit.
        load_rows = None
        ranks = self.exact_miss_ranks
        load_seconds = self.exact_load_seconds
        fid_head = reason.split("+", 1)[0]
        fid_replay = fid_head in ("escalate", "sample", "close")
        commit_rows = None
        if fid_replay:
            tops = self._argmax_ids(result) if not pools else self._top_ids(result, pools)
            commit_rows = leading_accept(tops, proposals) + 1 if tops else 1
            load_rows = range(commit_rows)
            ranks = self._fid_sample_ranks if fid_head == "sample" else self._fid_esc_ranks
            load_seconds = self._fid_load_seconds
        elif reason == "jump":
            tops = self._argmax_ids(result) if not pools else self._top_ids(result, pools)
            count = leading_accept(tops, proposals) + 1 if tops else 1
            load_rows = jump_start_rows(count)
        first = doubt_rows(pools, self.exact_margin, self.exact_top_prob, limit) if pools else ()
        wanted = experts_to_load(
            getattr(plan, "true", None) or [],
            getattr(plan, "selected_picks", None) or [],
            first,
            limit,
            ranks=ranks,
            rows=load_rows,
        )
        drive = getattr(self.base, "drive", None)
        card_slices = bool(getattr(plan, "card_slices", False))
        needs_bias = bias_needs_exact(drive) and not (self.exact_decode and self._exact_bias_installed)
        if fid_replay and card_slices:
            # The slice route is already the true route. The residency bonus would republish for nothing.
            needs_bias = False
        payload = dict(
            reason=reason,
            replayed=False,
            loaded=0,
            left=len(wanted),
            ms=0.0,
            position=position,
            wanted=len(wanted),
            ranks=int(ranks),
            rows=None if load_rows is None else [int(row) for row in load_rows],
            experts=[list(pair) for pair in wanted],
        )
        # The slice route is already the unbiased top-6. Reloading nothing does not change the token.
        if not wanted and (card_slices or not needs_bias):
            payload["skipped"] = "already-exact"
            self._note_exact(payload)
            return result
        if plan is None or getattr(plan, "cards", None) is None or getattr(plan, "pager", None) is None:
            payload["skipped"] = "no-cards"
            self._note_exact(payload)
            return result
        pre_ids = self._argmax_ids(result) if fid_replay else None
        started = time.perf_counter()
        restore = None
        self._exacting = True
        try:
            plan.pager.abandon_token()
            loaded, missing = (0, list(wanted))
            if wanted:
                loaded, missing = plan.pager.force_resident(wanted, seconds=load_seconds)
            if needs_bias:
                from ..tt.serving_bias import use_exact_bias

                restore = use_exact_bias(drive)
            trace = getattr(self.base, "trace", None)
            if trace is not None:
                trace.exact_restore_pair = True
            if self.sampler is None:
                result = self.verifier.verify(tokens, position)
            else:
                result = self.verifier.verify(tokens, position, candidates=True)
        except BaseException:
            self._exact_bias_restore = restore
            raise
        finally:
            self._exacting = False
        # Commit ends the token, and on this tree the flush after it does. Restoring
        # here republishes into a held permit.
        self._exact_bias_restore = restore
        payload.update(
            replayed=True,
            loaded=loaded,
            left=len(missing),
            ms=round((time.perf_counter() - started) * 1000, 3),
        )
        if fid_replay:
            post_ids = self._argmax_ids(result)
            compared = min(len(pre_ids), len(post_ids))
            flips = sum(pre_ids[i] != post_ids[i] for i in range(compared))
            kept = min(compared, commit_rows)
            committed_flips = sum(pre_ids[i] != post_ids[i] for i in range(kept))
            payload["flips"] = flips
            payload["rows_compared"] = compared
            if stats_enabled():
                COUNTERS.add(
                    exact_replays=1,
                    exact_loaded=loaded,
                    exact_left=len(missing),
                    exact_ms=payload["ms"],
                    exact_rows=compared,
                    exact_flips=flips,
                    exact_committed_flips=committed_flips,
                    sample_replays=int(fid_head == "sample"),
                )
        self._note_exact(payload)
        if pools:
            import json

            diff = slice_confidence(pools, pre_tops, self._argmax_ids(result))
            print("EXACT_DIFF " + json.dumps(dict(position=int(position), rows=diff)), flush=True)
        return result

    def _head(self, count):
        return self.verifier.head if count == self.device_drafts else None

    def fidelity_snapshot(self):
        """Counter values plus pager totals, or None when fidelity stats are off."""
        if not stats_enabled():
            return None
        try:
            out = COUNTERS.as_dict()
        except Exception:
            note_counter_error("snapshot")
            return None
        plan = getattr(getattr(self, "verifier", None), "plan", None)
        pager = getattr(plan, "pager", None)
        if pager is None or not hasattr(pager, "stats"):
            return out
        stats = pager.stats()
        for key in ("loads_completed", "background_enqueued_total", "published_total"):
            if key in stats:
                out[key] = stats[key]
        return out

    def _fid_pass_delta(self):
        """This pass's slice and wait deltas for the pass log. None when stats are off."""
        if not stats_enabled():
            return None
        try:
            snap = self.fidelity_snapshot()
        except Exception:
            note_counter_error("pass")
            return None
        if snap is None:
            return None
        previous = getattr(self, "_fid_last", None)
        self._fid_last = snap
        if previous is None:
            previous = {key: 0.0 if isinstance(value, float) else 0 for key, value in snap.items()}
        change = delta(previous, snap)
        if change is None:
            return None
        return {
            "slice_picks": change.get("slice_picks"),
            "slice_mass": change.get("slice_mass"),
            "wait_ms": change.get("wait_ms"),
            "exact": {
                "replays": change.get("exact_replays"),
                "flips": change.get("exact_flips"),
                "rows": change.get("exact_rows"),
                "ms": change.get("exact_ms"),
            },
        }

    def _log_pass(
        self, position, proposals, accepted, started, drafted, verified, finished, commit_stats, gaps, drafted_rows
    ):
        if self.log_path is None:
            return
        fid = self._fid_pass_delta()
        stats = getattr(self.base.trace, "last_stats", {}) or {}
        zero = stats.get("zero_stats", {})
        plan = getattr(self.verifier, "plan", None)
        walls = stats.get("native_trace_wall_ns")
        alts = getattr(self.drafter, "last_alts", None) or []
        if [item["token"] for item in alts] != proposals[: len(alts)]:
            alts = []
        self.passes.append(
            dict(
                position=position,
                **({"attr_pass_id": self._attr_pass_id} if getattr(self, "_attr_pass_id", None) is not None else {}),
                proposed=len(proposals),
                drafted_rows=drafted_rows,
                accepted=accepted,
                rows=getattr(plan, "rows", None),
                confidence=[
                    round(float(value), 3) for value in (getattr(self.drafter, "last_confidence", None) or [])
                ],
                gaps=[None if gap == float("inf") else round(gap, 3) for gap in gaps],
                draft_ms=(drafted - started) * 1000,
                verify_ms=(verified - drafted) * 1000,
                finish_ms=(finished - verified) * 1000,
                capture_ms=stats.get("capture_ms"),
                prepare_ms=stats.get("prepare_ms"),
                replay_ms=stats.get("replay_ms"),
                host_state_ms=stats.get("host_state_ms"),
                segment_ms=[round(value / 1e6, 3) for value in walls] if walls else None,
                route_readback_ms=zero.get("route_readback_ms"),
                reservation_ms=zero.get("segment_reservation_ms"),
                boundary_ms=zero.get("boundary_ms"),
                budget=dict(
                    getattr(plan, "budget", {}) or {},
                    **(getattr(getattr(self.drafter, "device", None), "last_budget", None) or {}),
                ),
                substitutions=commit_stats.get("substitutions") if commit_stats else None,
                slab_dropped=getattr(getattr(plan, "index", None), "dropped", None),
                **(self._last_exact or {}),
                draft_token=[item["token"] for item in alts],
                draft_alt=[item["alt"] for item in alts],
                draft_margin=[item["margin"] for item in alts],
                draft_rank=[item["rank"] for item in alts],
                suffix=self.last_suffix,
                redrafted=self.last_redraft,
                **({} if fid is None else {"fid": fid}),
            )
        )
        if len(self.passes) % 16 == 1:
            self.flush_passes()

    def flush_passes(self):
        import json

        if self.log_path is None:
            return
        temporary = self.log_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.passes))
        temporary.replace(self.log_path)
        if self.tap_log:
            import torch

            torch.save(
                dict(rows=self.tap_log, prefill=self._prefill_log), self.log_path.with_suffix(".taps.pt")
            )

    def close(self):
        # The last pass has no later draft. Flush it before the pager refuses to close.
        self._flush_token_end()
        self.flush_passes()
        self.base.close()


class DSparkShadowEngine(DSparkDeviceEngine):
    """Serve plain one-row decode and log what the drafter proposed at each step.

    The log answers the acceptance question on the real target, before any
    verifier exists: compare each step's drafts with the tokens that followed.
    """

    def __init__(self, base_engine, drafter, *, drafts=5, path):
        super().__init__(base_engine, drafter, None, drafts=drafts)
        self.path = path
        self.records = []

    def reset(self):
        super().reset()
        self.records = []

    def decode_batch(self, max_tokens, stop_ids=()):
        token = self.base.decode_next()
        self._stats["generated_tokens"] += 1
        if self._seeded and self._latest_taps is not None:
            before = time.perf_counter()
            proposals = self.drafter.draft(token, self._latest_taps, self.base.position - 1)
            elapsed = time.perf_counter() - before
            self._stats["draft_seconds"] += elapsed
            self._stats["drafts_proposed"] += len(proposals)
            self.records.append(
                dict(
                    position=self.base.position,
                    token=token,
                    drafts=proposals,
                    seconds=elapsed,
                    budget=self._step_budget(),
                )
            )
            if len(self.records) % 32 == 0:
                self.flush_records()
        if self.guard_watch or self.guard_want_close:
            self._guard_note_close(SimpleNamespace(predictions=[token], candidates=None, logits=None))
        return [token]

    def _step_budget(self):
        stats = getattr(getattr(self.base, "trace", None), "last_stats", None) or {}
        zero = stats.get("zero_stats", {})
        prepare = stats.get("prepare_stats", {})
        result = {key: stats.get(key) for key in ("total_ms", "capture_ms", "host_state_ms", "paging_ms")}
        result["prepare"] = {k: prepare.get(k) for k in ("total_ms", "hash_ms", "attention_prepare_ms", "engram_upload_ms")}
        result["prepare"]["engram_wait_ms"] = prepare.get("engram_lookup_wait_ms")
        result["zero"] = {
            k: zero.get(k)
            for k in (
                "boundary_ms",
                "route_readback_ms",
                "replay_dispatch_ms",
                "segment_completion_ms",
                "segment_reservation_ms",
                "completion_wait_ms",
                "reservation_wait_ms",
                "substitutions",
            )
        }
        walls = stats.get("native_trace_wall_ns")
        result["segment_ms"] = [round(value / 1e6, 3) for value in walls] if walls else None
        return result

    def flush_records(self):
        import json

        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.records))
        temporary.replace(self.path)

    def close(self):
        self.flush_records()
        super().close()
