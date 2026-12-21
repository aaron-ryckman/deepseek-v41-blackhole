"""Stuck-reasoning escalation and sampled exact replay. No torch and no cards."""

import json
import os
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, EscalationPolicy, FidelityCounters, dup_fraction


@pytest.fixture(autouse=True)
def _reset_counters():
    """COUNTERS is a process-wide singleton; leave it as found so other test files see a fresh one."""
    saved = dict(vars(COUNTERS))
    vars(COUNTERS).update(vars(FidelityCounters()))
    yield
    vars(COUNTERS).clear()
    vars(COUNTERS).update(saved)


def _fid_env(monkeypatch, **values):
    for key in list(os.environ):
        if key.startswith("QWEN38_DS41_FID_"):
            monkeypatch.delenv(key, raising=False)
    for key, value in values.items():
        monkeypatch.setenv("QWEN38_DS41_FID_" + key, str(value))


def _policy(monkeypatch, **values):
    _fid_env(monkeypatch, **values)
    policy = EscalationPolicy()
    policy.begin(True)
    return policy


def test_dup_fraction_needs_two_ngrams_and_counts_repeats():
    assert dup_fraction([]) == 0.0
    assert dup_fraction([1, 2, 1, 2], n=16) == 0.0
    assert dup_fraction(list(range(31))) == 0.0
    assert dup_fraction(list(range(64))) == 0.0
    # Five digrams, two distinct: the repeated pair is three of the five.
    assert dup_fraction([1, 2, 1, 2, 1, 2], n=2) == pytest.approx(1.0 - 2.0 / 5.0)
    loop = list(range(16)) * 16
    assert len(loop) == 256
    assert dup_fraction(loop) > 0.5
    # Only the tail is measured, so a long unique prefix does not hide the loop.
    assert dup_fraction(list(range(1000)) + loop) > 0.5


def test_escalation_opens_at_esc_after_only_while_thinking(monkeypatch):
    policy = _policy(monkeypatch, ESC_AFTER=10, ESC_WINDOW=5, ESC_EVERY=8)
    assert policy.priority is True
    assert policy.wait_ms == pytest.approx(8.0)
    assert policy.ranks == 6
    assert policy.load_seconds == pytest.approx(1.0)
    assert policy.update(False, 10, [], 0.0) is None
    assert policy.active is False and policy.windows == 0
    assert policy.update(True, 9, [], 0.0) is None
    assert policy.update(True, 10, [], 0.0) == "open"
    assert policy.active is True
    assert policy.windows == 1
    assert policy.opened_at_tokens == 10
    assert policy.next_at == 10


def test_escalation_does_not_open_on_a_repeated_16_token_loop(monkeypatch):
    policy = _policy(monkeypatch, ESC_AFTER=4, ESC_LOOP_DUP=0.5)
    loop = list(range(16)) * 16
    assert dup_fraction(loop) > 0.5
    assert policy.update(True, 4, loop, 0.0) is None
    assert policy.windows == 0 and policy.active is False
    # A loop does not burn the window. A later non-loop at the same count still opens.
    assert policy.update(True, 4, list(range(64)), 0.0) == "open"
    assert policy.windows == 1


def test_escalation_closes_after_the_window_and_when_thinking_closes(monkeypatch):
    policy = _policy(monkeypatch, ESC_AFTER=10, ESC_WINDOW=5, ESC_EVERY=8, ESC_MAX_S=100, ESC_MAX_WINDOWS=3)
    assert policy.update(True, 10, [], 0.0) == "open"
    assert policy.update(True, 14, [], 1.5) is None
    assert policy.seconds_used == pytest.approx(1.5)
    assert policy.update(True, 15, [], 4.0) == "close"
    assert policy.active is False
    assert policy.closed == 0
    assert policy.closed_by_thinking is False
    assert policy.seconds_used == pytest.approx(4.0)
    assert policy.next_at == 23
    assert policy.update(True, 23, [], 4.0) == "open"
    assert policy.update(False, 23, [], 7.0) == "close"
    assert policy.closed == 1
    assert policy.closed_by_thinking is True
    assert policy.seconds_used == pytest.approx(7.0)
    assert policy.active is False


def test_escalation_rearms_after_every(monkeypatch):
    policy = _policy(monkeypatch, ESC_AFTER=10, ESC_WINDOW=5, ESC_EVERY=8, ESC_MAX_WINDOWS=3, ESC_MAX_S=100)
    assert policy.update(True, 10, [], 0.0) == "open"
    assert policy.update(True, 15, [], 1.0) == "close"
    assert policy.next_at == 23
    assert policy.update(True, 22, [], 1.0) is None
    assert policy.update(True, 23, [], 1.0) == "open"
    assert policy.windows == 2
    assert policy.opened_at_tokens == 23


def test_escalation_respects_max_windows_and_max_seconds(monkeypatch):
    capped = _policy(monkeypatch, ESC_AFTER=1, ESC_WINDOW=1, ESC_EVERY=1, ESC_MAX_WINDOWS=1, ESC_MAX_S=100)
    assert capped.update(True, 1, [], 0.0) == "open"
    assert capped.update(True, 2, [], 1.0) == "close"
    assert capped.update(True, 3, [], 1.0) is None
    assert capped.windows == 1 and capped.active is False

    timed = _policy(monkeypatch, ESC_AFTER=1, ESC_WINDOW=100, ESC_EVERY=1, ESC_MAX_WINDOWS=5, ESC_MAX_S=10)
    assert timed.update(True, 1, [], 0.0) == "open"
    assert timed.update(True, 2, [], 4.0) is None
    assert timed.seconds_used == pytest.approx(4.0)
    assert timed.update(True, 3, [], 10.0) == "close"
    assert timed.seconds_used == pytest.approx(10.0)
    assert timed.update(True, 4, [], 10.0) is None
    assert timed.windows == 1

    partial = _policy(monkeypatch, ESC_AFTER=1, ESC_WINDOW=4, ESC_EVERY=1, ESC_MAX_WINDOWS=5, ESC_MAX_S=10)
    assert partial.update(True, 1, [], 0.0) == "open"
    assert partial.update(True, 5, [], 3.0) == "close"
    assert partial.seconds_used == pytest.approx(3.0)
    assert partial.update(True, 6, [], 3.0) == "open"
    assert partial.update(True, 8, [], 12.0) == "close"
    assert partial.seconds_used == pytest.approx(12.0)
    assert partial.update(True, 20, [], 12.0) is None
    assert partial.windows == 2


class _Taps:
    def __getitem__(self, index):
        return self


def _plan(true, selected):
    pager = SimpleNamespace(abandoned=0, loaded=[], seconds=[])

    def abandon_token():
        pager.abandoned += 1

    def force_resident(wanted, seconds=30):
        pager.loaded.append(list(wanted))
        pager.seconds.append(seconds)
        return len(wanted), []

    pager.abandon_token = abandon_token
    pager.force_resident = force_resident
    plan = SimpleNamespace(
        true=true, selected_picks=selected, card_slices=True, cards=object(), pager=pager
    )
    return plan, pager


def _owner(verify, plan):
    base = SimpleNamespace(
        capacity=64,
        vocab_size=100,
        position=10,
        pending=20,
        prediction=20,
        logical_position=11,
        drive=SimpleNamespace(next_position=10, model=SimpleNamespace(blocks=[])),
        poisoned=False,
        trace=SimpleNamespace(exact_restore_pair=False, exact_active=False),
        reset=lambda: None,
    )
    base._room = lambda count: None
    drafter = SimpleNamespace(
        draft=lambda *args, count, head, **kwargs: [21, 22, 23, 24, 25][:count],
        commit=lambda *args, **kwargs: None,
        device=None,
        reset=lambda: None,
    )

    def commit(count):
        base.drive.next_position = base.position + count

    verifier = SimpleNamespace(
        plan=plan,
        prepare=lambda position: (plan, 0.0),
        head=None,
        verify=verify,
        commit=commit,
        taps=lambda count: _Taps(),
    )
    owner = DSparkDeviceEngine(base, drafter, verifier)
    owner._seeded, owner._latest_taps = True, _Taps()
    owner.exact_on_doubt = False
    owner.exact_decode = False
    return owner


def _events(text):
    found = []
    for line in text.splitlines():
        if '"event": "fid_escalate"' in line:
            found.append(json.loads(line))
    return found


def _exact_lines(text):
    return [json.loads(line.split(" ", 1)[1]) for line in text.splitlines() if line.startswith("EXACT_PASS ")]


def test_escalated_replay_loads_committed_rows_and_records_flips(monkeypatch, capsys):
    import models.demos.blackhole.deepseek_v41.tt.serving_bias as serving_bias

    _fid_env(monkeypatch, ESCALATE=1, ESC_RANKS=4, ESC_LOAD_S=1.25)
    bias_calls = []
    monkeypatch.setattr(serving_bias, "bias_needs_exact", lambda drive: True)
    monkeypatch.setattr(
        serving_bias, "use_exact_bias", lambda drive: bias_calls.append(drive) or (lambda: None)
    )
    calls = {"n": 0}

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[21, 22, 99, 98, 97, 96], candidates=None)
        return SimpleNamespace(logits=None, predictions=[7, 22, 99, 50, 97, 96], candidates=None)

    # Rank index 3 is inside ESC_RANKS 4. Index 4 is not. Only the committed rows load.
    true = [[[1, 2, 3, 100 + row, 200 + row, 6] for row in range(6)]]
    selected = [[[1, 2, 3, 4, 5, 6] for _ in range(6)]]
    plan, pager = _plan(true, selected)
    before = COUNTERS.as_dict()
    owner = _owner(verify, plan)
    owner._fid_escalated = True
    assert plan.card_slices is True
    assert owner.decode_batch(6) == [7]
    assert calls["n"] == 2
    assert pager.loaded == [[(0, 100), (0, 101), (0, 102)]]
    assert pager.seconds == [pytest.approx(1.25)]
    assert bias_calls == []
    payload = _exact_lines(capsys.readouterr().out)[0]
    assert payload["reason"] == "escalate"
    assert payload["ranks"] == 4
    assert payload["rows"] == [0, 1, 2]
    assert payload["flips"] == 2
    assert payload["rows_compared"] == 6
    assert payload["replayed"] is True
    delta = {key: COUNTERS.as_dict()[key] - before[key] for key in before}
    assert delta["exact_replays"] == 1
    assert delta["sample_replays"] == 0
    assert delta["exact_loaded"] == 3
    assert delta["exact_rows"] == 6
    assert delta["exact_flips"] == 2
    assert delta["exact_committed_flips"] == 1
    assert delta["esc_passes"] == 1
    assert delta["esc_tokens"] == 1
    assert owner._last_exact["exact_reason"] == "escalate"


def test_escalate_reason_wins_and_joins_doubt(monkeypatch):
    _fid_env(monkeypatch, ESCALATE=1)
    owner = _owner(lambda *args, **kwargs: None, _plan([[]], [[]])[0])
    owner._fid_escalated = True
    owner._fid_sample_now = True
    plain = SimpleNamespace(predictions=[21], candidates=None)
    assert owner._exact_reason([21], plain) == "escalate"
    owner._fid_escalated = False
    assert owner._exact_reason([21], plain) == "sample"
    owner._fid_escalated = True
    owner.exact_decode = True
    assert owner._exact_reason([21], plain) == "escalate+exact-decode"
    owner.exact_decode = False
    owner.exact_on_doubt = True
    owner.exact_margin = 1.0
    owner.exact_top_prob = 0.5
    tight = SimpleNamespace(predictions=[7], candidates=[([0.0, 0.0], [7, 8])])
    assert owner._exact_reason([21], tight) == "escalate+doubt"
    owner._fid_escalated = False
    assert owner._exact_reason([21], tight) == "sample+doubt"


def test_sample_every_second_pass_replays(monkeypatch, capsys):
    _fid_env(monkeypatch, SAMPLE_EVERY=2, SAMPLE_RANKS=2, ESC_RANKS=6)
    calls = {"n": 0}
    seen = []

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        seen.append(bool(owner.base.trace.exact_active))
        return SimpleNamespace(logits=None, predictions=[21, 99, 23, 24, 25, 26], candidates=None)

    true = [[[1, 100 + row, 200 + row, 4, 5, 6] for row in range(6)]]
    selected = [[[1, 2, 3, 4, 5, 6] for _ in range(6)]]
    plan, pager = _plan(true, selected)
    before = COUNTERS.as_dict()
    owner = _owner(verify, plan)
    per_pass = []
    for _ in range(4):
        start = calls["n"]
        owner.decode_batch(6)
        per_pass.append(calls["n"] - start)
        assert owner._fid_sample_now is False
    assert per_pass == [1, 2, 1, 2]
    assert seen == [False, True, True, False, True, True]
    assert owner.base.trace.exact_active is False
    assert pager.loaded == [[(0, 100), (0, 101)], [(0, 100), (0, 101)]]
    assert pager.seconds == [pytest.approx(1.0), pytest.approx(1.0)]
    lines = _exact_lines(capsys.readouterr().out)
    assert [line["reason"] for line in lines] == ["sample", "sample"]
    assert all(line["ranks"] == 2 and line["replayed"] is True for line in lines)
    delta = {key: COUNTERS.as_dict()[key] - before[key] for key in before}
    assert delta["sample_replays"] == 2
    assert delta["exact_replays"] == 2
    assert delta["esc_passes"] == 0
    assert delta["esc_windows"] == 0


def test_fidelity_flags_off_do_not_replay(monkeypatch, capsys):
    _fid_env(monkeypatch)
    calls = {"n": 0}

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        return SimpleNamespace(logits=None, predictions=[99] * len(tokens), candidates=None)

    plan, pager = _plan([[[32, 1, 2, 3, 4, 5]]], [[[1, 2, 3, 4, 5, 6]]])
    owner = _owner(verify, plan)
    assert owner._fid_policy is None
    assert owner._fid_sample_every == 0
    assert owner.decode_batch(1) == [99]
    assert calls["n"] == 1
    assert owner._last_exact is None
    assert pager.loaded == []
    assert owner.base.trace.exact_active is False
    assert getattr(pager, "fid_force_priority", None) is None
    assert getattr(owner, "_fid_wait_override", None) is None
    out = capsys.readouterr().out
    assert "EXACT_PASS" not in out
    assert "fid_escalate" not in out


def test_fidelity_tick_opens_and_closes_and_begin_reverts(monkeypatch, capsys):
    _fid_env(
        monkeypatch,
        ESCALATE=1,
        ESC_AFTER=4,
        ESC_WINDOW=8,
        ESC_EVERY=10,
        ESC_MAX_WINDOWS=3,
        ESC_MAX_S=100,
        ESC_WAIT_MS=3.5,
    )
    plan, pager = _plan([[[1, 2, 3, 4, 5, 6]]], [[[1, 2, 3, 4, 5, 6]]])
    owner = _owner(lambda *args, **kwargs: None, plan)
    before = COUNTERS.as_dict()
    owner.fidelity_begin(thinking=True)
    assert owner.fidelity_tick(thinking_open=True, reasoning_tokens=3) is None
    assert owner.fidelity_tick(thinking_open=True, reasoning_tokens=4) == "open"
    assert owner._fid_escalated is True
    assert owner.base.trace.exact_active is True
    assert pager.fid_force_priority is True
    assert owner._fid_wait_override == pytest.approx(3.5)
    assert owner.fidelity_tick(thinking_open=True, reasoning_tokens=12) == "close"
    assert owner._fid_escalated is False
    assert owner.base.trace.exact_active is False
    assert pager.fid_force_priority is False
    assert owner._fid_wait_override is None
    assert COUNTERS.esc_closed == before["esc_closed"]
    assert owner.fidelity_tick(thinking_open=True, reasoning_tokens=22) == "open"
    assert owner.fidelity_tick(thinking_open=False, reasoning_tokens=22) == "close"
    assert COUNTERS.esc_closed - before["esc_closed"] == 1
    owner.fidelity_begin(thinking=True)
    assert owner.fidelity_tick(thinking_open=True, reasoning_tokens=4) == "open"
    owner.fidelity_begin(thinking=False)
    assert owner._fid_escalated is False
    assert owner.base.trace.exact_active is False
    assert COUNTERS.esc_closed - before["esc_closed"] == 1
    assert COUNTERS.esc_windows - before["esc_windows"] == 3
    owner.fidelity_tick(thinking_open=True, reasoning_tokens=4)
    owner.reset()
    assert owner._fid_escalated is False
    assert pager.fid_force_priority is False
    events = _events(capsys.readouterr().out)
    assert [event["state"] for event in events] == [
        "open",
        "close",
        "open",
        "close",
        "open",
        "close",
        "open",
        "close",
    ]
    assert events[1]["thinking_closed"] is False
    assert events[3]["thinking_closed"] is True
    assert events[-1]["thinking_closed"] is False


def test_session_ticks_once_per_batch_and_begins_once_per_request():
    class Engine:
        def __init__(self):
            self.capacity = 32
            self.poisoned = False
            self.script = list(range(11, 30))
            self.cursor = 0
            self.tokens = []
            self.begins = []
            self.ticks = []
            self.sampling_ready = False

        def reset(self):
            self.tokens = []

        def begin_turn(self, cold):
            return None

        def fidelity_begin(self, thinking):
            self.begins.append(thinking)

        def fidelity_tick(self, thinking_open, reasoning_tokens):
            self.ticks.append((thinking_open, reasoning_tokens))

        def prefill(self, token_ids, on_event=None):
            self.tokens.extend(token_ids)

        def decode_batch(self, max_tokens, stop_ids=()):
            out = []
            for _ in range(min(2, max_tokens)):
                token = self.script[self.cursor]
                self.cursor += 1
                out.append(token)
                self.tokens.append(token)
                if token in stop_ids:
                    break
            return out

    engine = Engine()
    session = DS41Session(SimpleNamespace(think_end_id=99), engine)
    first = session.complete([1], 6, think_budget=5)
    assert first.token_ids == [11, 12, 13, 14, 15, 99]
    assert engine.begins == [True]
    assert engine.ticks == [(True, 0), (True, 2), (True, 4)]
    session.complete([2], 4)
    assert engine.begins == [True, False]
    assert engine.ticks == [(True, 0), (True, 2), (True, 4), (False, 0), (False, 0)]
