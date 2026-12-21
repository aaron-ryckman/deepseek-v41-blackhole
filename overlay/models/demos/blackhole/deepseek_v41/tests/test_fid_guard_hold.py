"""Held replies and rejected draft rows.

RESAMPLE keeps tokens off the client until the attempt is kept. The guard and
the reasoning count still run on each committed token. A ``</think>`` on a
draft row the sampler rejected is not this think closing.
"""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.runaway_guard import (
    NUDGE_TEXT,
    committed_verify,
    note_from_verify,
)
from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine
from models.demos.blackhole.deepseek_v41.tt.fidelity import CLOSE_TOKEN, COUNTERS

NUDGE = (201, 202, 203)
THINK = 7
CLOSE = 99
_SCRIPT = [11, 12, 13, 14, 15, 16, 17, 18]
_FORCED = [11, 12, 13, 14, 15, 16, CLOSE, *NUDGE, 17, 18]
_GUARD_ATTRS = (
    "guard_checks",
    "guard_fires",
    "guard_fire_think_tokens",
    "guard_suppressed_by_loop",
    "guard_source",
    "guard_score_last",
)
_ENV = (
    "QWEN38_DS41_GUARD",
    "QWEN38_DS41_GUARD_MIN_TOKENS",
    "QWEN38_DS41_GUARD_EVERY",
    "QWEN38_DS41_GUARD_PATIENCE",
    "QWEN38_DS41_GUARD_MODEL",
    "QWEN38_DS41_DSML_RESAMPLE",
    "QWEN38_DS41_DSML_RESAMPLE_MAX",
    "QWEN38_DS41_SESSION_LCP",
    "QWEN38_DS41_SESSION_SLOTS",
    "QWEN38_DS41_SESSION_PARK_MIN",
)


def _encode(text, add_special_tokens=False):
    assert text == NUDGE_TEXT and add_special_tokens is False
    return list(NUDGE)


def _template():
    return SimpleNamespace(think_end_id=CLOSE, think_start_id=THINK, encode=_encode)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    for key in _ENV:
        monkeypatch.delenv(key, raising=False)
    saved = {name: getattr(COUNTERS, name) for name in _GUARD_ATTRS}
    yield
    for name, value in saved.items():
        setattr(COUNTERS, name, value)


def _guard_on(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_GUARD", "1")
    monkeypatch.setenv("QWEN38_DS41_GUARD_MIN_TOKENS", "4")
    monkeypatch.setenv("QWEN38_DS41_GUARD_EVERY", "2")
    monkeypatch.setenv("QWEN38_DS41_GUARD_PATIENCE", "2")


class HoldWatch(StubEngine):
    """Records how many tokens the client had seen at each decode and at the forced close."""

    def __init__(self, script, seen):
        super().__init__(script, capacity=128)
        self.seen = seen
        self.session = None
        self.seen_at_decode = []
        self.reasoning_at_close = None
        self.thinking_at_close = None
        self.seen_at_close = None
        self.begins = []
        self.ticks = []

    def fidelity_begin(self, thinking):
        self.begins.append(bool(thinking))

    def fidelity_tick(self, thinking_open, reasoning_tokens):
        self.ticks.append((bool(thinking_open), int(reasoning_tokens)))

    def decode_next(self):
        self.seen_at_decode.append(len(self.seen))
        return super().decode_next()

    def prefill(self, token_ids, on_event=None):
        if (
            list(token_ids) == [CLOSE]
            and self.reasoning_at_close is None
            and self.session is not None
        ):
            self.reasoning_at_close = self.session.reasoning_tokens
            self.thinking_at_close = self.session.thinking_open
            self.seen_at_close = len(self.seen)
        super().prefill(token_ids, on_event)


def _complete(monkeypatch, *, resample, prompt, script, max_tokens):
    _guard_on(monkeypatch)
    if resample:
        monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    else:
        monkeypatch.delenv("QWEN38_DS41_DSML_RESAMPLE", raising=False)
    seen = []
    engine = HoldWatch(script, seen)
    session = DS41Session(_template(), engine)
    engine.session = session
    result = session.complete(list(prompt), max_tokens, on_token=seen.append)
    return session, engine, result, seen


def test_resample_hold_fires_like_a_streamed_open_think(monkeypatch):
    held = _complete(monkeypatch, resample=True, prompt=[THINK, 1], script=_SCRIPT, max_tokens=12)
    streamed = _complete(monkeypatch, resample=False, prompt=[THINK, 1], script=_SCRIPT, max_tokens=12)
    for session, engine, result, seen in (held, streamed):
        assert result.token_ids == _FORCED
        assert seen == _FORCED
        assert session.reasoning_tokens == 6
        assert session.thinking_open is False
        assert engine.reasoning_at_close == 6
        assert engine.thinking_at_close is True
        assert engine.begins == [True]
        assert engine.ticks == [
            (True, 0),
            (True, 1),
            (True, 2),
            (True, 3),
            (True, 4),
            (True, 5),
            (False, 6),
            (False, 6),
        ]
        assert COUNTERS.guard_fires == 1
        assert COUNTERS.guard_fire_think_tokens == 6
        assert COUNTERS.guard_checks == 2
    held_engine, streamed_engine = held[1], streamed[1]
    assert held_engine.seen_at_decode == [0, 0, 0, 0, 0, 0, 0, 0]
    assert held_engine.seen_at_close == 0
    assert streamed_engine.seen_at_decode == [0, 1, 2, 3, 4, 5, 10, 11]
    assert streamed_engine.seen_at_close == 6


def test_closed_prompt_and_guard_off_do_not_force_a_close(monkeypatch):
    _guard_on(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    session, engine, result, seen = _complete(
        monkeypatch, resample=True, prompt=[THINK, CLOSE, 1], script=_SCRIPT, max_tokens=8
    )
    assert result.token_ids == _SCRIPT
    assert seen == _SCRIPT
    assert session.reasoning_tokens == 0
    assert session.thinking_open is False
    assert engine.begins == [False]
    assert engine.ticks == [(False, 0)] * 8
    assert engine.seen_at_decode == [0] * 8
    assert engine.reasoning_at_close is None
    assert engine.prefill_calls == [[THINK, CLOSE, 1]]
    assert COUNTERS.guard_fires == 0
    assert COUNTERS.guard_checks == 0

    monkeypatch.delenv("QWEN38_DS41_GUARD", raising=False)
    plain_seen = []
    plain_engine = HoldWatch([11, 12, 13, 14], plain_seen)
    plain = DS41Session(_template(), plain_engine)
    plain_engine.session = plain
    plain_result = plain.complete([THINK, 1], 4, on_token=plain_seen.append)
    assert plain_result.token_ids == [11, 12, 13, 14]
    assert CLOSE not in plain_result.token_ids
    assert plain.reasoning_tokens == 4
    assert plain.thinking_open is True
    assert plain_engine.begins == [True]
    assert plain_engine.prefill_calls == [[THINK, 1]]

    quiet_seen = []
    quiet_engine = HoldWatch([11, 12, 13, 14], quiet_seen)
    quiet = DS41Session(_template(), quiet_engine)
    quiet_engine.session = quiet
    quiet_result = quiet.complete([1], 4, on_token=quiet_seen.append)
    assert quiet_result.token_ids == [11, 12, 13, 14]
    assert quiet.reasoning_tokens == 0
    assert quiet.thinking_open is False
    assert quiet_engine.begins == [False]


def _verify_pools():
    weak = ([3.0], [10])
    strong = ([4.0, 0.0], [CLOSE_TOKEN, 3])
    return SimpleNamespace(candidates=[weak, strong], logits=None, predictions=None)


def _device():
    base = SimpleNamespace(
        capacity=8,
        vocab_size=32,
        position=1,
        pending=1,
        prediction=1,
        logical_position=1,
        drive=SimpleNamespace(next_position=1),
        poisoned=False,
        trace=None,
    )
    base.begin_turn = lambda cold: None
    base.reset = lambda: None
    drafter = SimpleNamespace(device=None, reset=lambda: None)
    return DSparkDeviceEngine(base, drafter, SimpleNamespace(plan=None))


def test_rejected_draft_close_is_not_scored(monkeypatch):
    full = _verify_pools()
    sliced = committed_verify(full, 1)
    assert note_from_verify(sliced, want=False, read_pool=None)["rank"] is None
    assert note_from_verify(full, want=False, read_pool=None)["rank"] == 1
    assert note_from_verify(committed_verify(full, None), want=False, read_pool=None)["rank"] == 1

    owner = _device()
    owner.guard_watch = True
    owner._guard_note_close(full, consumed=1)
    assert owner.guard_last["rank"] is None and owner.guard_last["prob"] == 0.0
    owner.guard_watch = True
    owner._guard_note_close(full, consumed=2)
    assert owner.guard_last["rank"] == 1
    owner.guard_watch = True
    owner._guard_note_close(full, consumed=None)
    assert owner.guard_last["rank"] == 1
    owner.guard_watch = True
    owner._guard_note_close(
        SimpleNamespace(candidates=None, logits=None, predictions=[10, CLOSE_TOKEN]),
        consumed=1,
    )
    assert owner.guard_last is None
    owner.guard_watch = True
    owner._guard_note_close(
        SimpleNamespace(candidates=None, logits=None, predictions=[10, CLOSE_TOKEN]),
        consumed=None,
    )
    assert owner.guard_last == {"rank": 1, "prob": None}

    class DraftClose(StubEngine):
        def __init__(self, script, keep):
            super().__init__(script, capacity=64)
            self.keep = keep
            self.guard_last = None
            self.guard_watch = False
            self.guard_want_close = False

        def decode_batch(self, max_tokens, stop_ids=()):
            token = self.decode_next()
            viewed = committed_verify(_verify_pools(), 1 if self.keep else None)
            if self.guard_watch or self.guard_want_close:
                self.guard_last = note_from_verify(viewed, want=False, read_pool=None)
            if token in stop_ids:
                return [token]
            return [token]

    _guard_on(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    kept = DS41Session(_template(), DraftClose(_SCRIPT, True))
    kept_ids = kept.complete([THINK, 1], 12).token_ids
    assert kept_ids == _FORCED
    assert kept.reasoning_tokens == 6
    assert COUNTERS.guard_fires == 1

    monkeypatch.delenv("QWEN38_DS41_DSML_RESAMPLE", raising=False)
    streamed = DS41Session(_template(), DraftClose(_SCRIPT, True))
    assert streamed.complete([THINK, 1], 12).token_ids == kept_ids
    assert streamed.reasoning_tokens == 6
    assert COUNTERS.guard_fires == 1

    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    blind = DS41Session(_template(), DraftClose(_SCRIPT, False))
    assert blind.complete([THINK, 1], 8).token_ids == _SCRIPT
    assert COUNTERS.guard_fires == 0
    assert COUNTERS.guard_checks == 2
    assert COUNTERS.guard_score_last < 0.5


def test_lcp_and_slots_refire_on_the_next_open_think(monkeypatch):
    _guard_on(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_DSML_RESAMPLE", "1")
    monkeypatch.setenv("QWEN38_DS41_SESSION_LCP", "1")
    monkeypatch.setenv("QWEN38_DS41_SESSION_SLOTS", "3")
    seen = []
    engine = HoldWatch(list(range(11, 27)), seen)
    session = DS41Session(_template(), engine)
    engine.session = session
    first = session.complete([THINK, 1], 12, on_token=seen.append)
    assert first.reset is True
    assert first.token_ids == _FORCED
    assert session.reasoning_tokens == 6
    assert COUNTERS.guard_fires == 1
    assert engine.seen_at_decode == [0] * 8
    prompt = list(session.committed) + [THINK]
    before = len(seen)
    second = session.complete(prompt, 12, on_token=seen.append)
    assert second.reset is False
    assert second.prefix_reused == len(prompt) - 1
    assert second.token_ids == [19, 20, 21, 22, 23, 24, CLOSE, *NUDGE, 25, 26]
    assert session.reasoning_tokens == 6
    assert COUNTERS.guard_fires == 1
    assert engine.seen_at_decode[8:] == [before] * 8
    assert seen == first.token_ids + second.token_ids
