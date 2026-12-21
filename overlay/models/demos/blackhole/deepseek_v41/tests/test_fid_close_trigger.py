"""Close-rank escalation. No torch and no cards.

The trigger is default off. ``count`` keeps the existing window. ``close`` replays a
reasoning pass whose head ranks ``</think>`` inside the threshold, and ``both``
does that and the window.
"""

import json
import os
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine
from models.demos.blackhole.deepseek_v41.tt import fidelity
from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    CLOSE_TOKEN,
    COUNTERS,
    FidelityCounters,
    close_rank,
    close_rank_dense,
    close_trigger,
    delta,
    stats_enabled,
)


@pytest.fixture(autouse=True)
def _reset_counters():
    """COUNTERS is a process-wide singleton; leave it as found so other files see a fresh one."""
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


def _pool(rank, argmax=50):
    """One row where ``</think>`` sits at 1-based ``rank``. ``argmax`` is rank 1 when rank > 1."""
    ids, scores = [], []
    for place in range(rank - 1):
        ids.append(argmax if place == 0 else 3000 + place)
        scores.append(float(100 - place))
    ids.append(CLOSE_TOKEN)
    scores.append(10.0)
    ids.append(4000 + rank)
    scores.append(1.0)
    return (scores, ids)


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
    return SimpleNamespace(
        true=true,
        selected_picks=selected,
        card_slices=True,
        cards=object(),
        pager=pager,
        token_rows=object(),
        token_top=object(),
    ), pager


def _miss_plan(rows=1):
    true = [[[9, 2, 3, 4, 5, 6] for _ in range(rows)]]
    selected = [[[1, 2, 3, 4, 5, 6] for _ in range(rows)]]
    return _plan(true, selected)


class _Taps:
    def __getitem__(self, index):
        return self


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


def _close_lines(text):
    return [json.loads(line) for line in text.splitlines() if '"event": "fid_close_trigger"' in line]


def _exact_lines(text):
    return [json.loads(line.split(" ", 1)[1]) for line in text.splitlines() if line.startswith("EXACT_PASS ")]


def _patch_bias(monkeypatch):
    import models.demos.blackhole.deepseek_v41.tt.serving_bias as serving_bias

    calls = []
    monkeypatch.setattr(serving_bias, "bias_needs_exact", lambda drive: True)
    monkeypatch.setattr(serving_bias, "use_exact_bias", lambda drive: calls.append(drive) or (lambda: None))
    return calls


def test_close_rank_orders_by_score_then_lower_id():
    assert close_rank([9.0, 7.0, 5.0], [10, 11, CLOSE_TOKEN]) == 3
    assert close_rank([9.0, 8.0, 7.0, 5.0], [10, 11, 12, CLOSE_TOKEN]) == 4
    assert close_rank([1.0, 9.0], [10, CLOSE_TOKEN]) == 1
    # An equal score yields to the lower id, whichever column is first.
    assert close_rank([3.0, 3.0], [CLOSE_TOKEN, 5]) == 2
    assert close_rank([3.0, 3.0], [5, CLOSE_TOKEN]) == 2
    assert close_rank([3.0, 3.0], [CLOSE_TOKEN, CLOSE_TOKEN + 1]) == 1
    # A repeated id counts once, at its best finite score. NaN is not a score.
    assert close_rank([1.0, 9.0, 4.0], [10, 10, CLOSE_TOKEN]) == 2
    assert close_rank([1.0, 4.0, 3.0], [CLOSE_TOKEN, 8, CLOSE_TOKEN]) == 2
    assert close_rank([float("nan"), 2.0, 1.0], [9, 9, CLOSE_TOKEN]) == 2
    assert close_rank([5.0, 4.0], [50, 51]) is None
    assert close_rank([5.0, 4.0], [50, 51], token=51) == 2
    assert close_rank_dense([0.0, 5.0, 3.0, 9.0], token=1) == 2
    assert close_rank_dense([0.0, 5.0, 3.0, 9.0], token=3) == 1
    assert close_rank_dense([0.0, 1.0], token=CLOSE_TOKEN) is None
    row = [0.0] * (CLOSE_TOKEN + 1)
    row[4] = 9.0
    row[8] = 7.0
    row[CLOSE_TOKEN] = 5.0
    assert close_rank_dense(row) == 3


def test_close_trigger_hides_fields_until_selected(monkeypatch):
    _fid_env(monkeypatch)
    assert close_trigger() == "count"
    assert stats_enabled() is False
    hidden = COUNTERS.as_dict()
    assert "esc_close_triggers" not in hidden
    for raw in ("", "count", "nope", "CLOSE"):
        monkeypatch.setenv("QWEN38_DS41_FID_ESC_TRIGGER", raw)
        assert close_trigger() == "count"
        assert "esc_close_triggers" not in COUNTERS.as_dict()
        assert "esc_close_triggers" not in delta(hidden, COUNTERS.as_dict())
    monkeypatch.setenv("QWEN38_DS41_FID_ESC_TRIGGER", "close")
    assert close_trigger() == "close"
    assert stats_enabled() is True
    shown = COUNTERS.as_dict()
    assert shown["esc_close_triggers"] == 0
    assert shown["esc_close_flips"] == 0
    assert shown["esc_close_served_closes"] == 0
    COUNTERS.add(esc_close_triggers=2, esc_close_flips=1, esc_close_served_closes=1)
    got = delta(shown, COUNTERS.as_dict())
    assert got["esc_close_triggers"] == 2
    assert got["esc_close_flips"] == 1
    assert got["esc_close_served_closes"] == 1
    assert type(got["esc_close_triggers"]) is int
    monkeypatch.setenv("QWEN38_DS41_FID_ESC_TRIGGER", "both")
    assert close_trigger() == "both"
    assert "esc_close_triggers" in COUNTERS.as_dict()


def test_bad_close_rank_raises_like_other_int_env(monkeypatch):
    _fid_env(monkeypatch, ESC_TRIGGER="close", ESC_CLOSE_RANK="nope")
    plan, _ = _miss_plan()
    with pytest.raises(ValueError):
        _owner(lambda *args, **kwargs: None, plan)


def test_candidate_scan_is_enabled_only_for_close_modes(monkeypatch):
    plan, _ = _miss_plan()

    def _drive(trigger):
        if trigger is None:
            _fid_env(monkeypatch)
        else:
            _fid_env(monkeypatch, ESC_TRIGGER=trigger)
        owner = _owner(lambda *args, **kwargs: None, plan)
        return getattr(owner.base.drive, "device_token_top", False)

    assert _drive(None) is False
    assert _drive("count") is False
    assert _drive("nope") is False
    assert _drive("close") is True
    assert _drive("both") is True
    _fid_env(monkeypatch, ESC_TRIGGER="close")
    base = SimpleNamespace(capacity=4, vocab_size=8)
    DSparkDeviceEngine(base, SimpleNamespace(), SimpleNamespace())


def test_rank_sources_are_logits_pool_or_a_rank_one_prediction(monkeypatch):
    _fid_env(monkeypatch, ESC_TRIGGER="close", ESC_CLOSE_RANK=12)
    plan, _ = _miss_plan()
    reads = {"n": 0}

    def candidates():
        reads["n"] += 1
        if reads["n"] == 1:
            raise RuntimeError("read failed")
        return [_pool(3, argmax=50), ([1.0], [70])]

    plan.candidates = candidates
    owner = _owner(lambda *args, **kwargs: None, plan)
    owner.fidelity_begin(thinking=True)
    row = [0.0] * (CLOSE_TOKEN + 1)
    for index in range(11):
        row[index] = 50.0 - index
    row[CLOSE_TOKEN] = 1.0
    dense = SimpleNamespace(logits=[row], predictions=None, candidates=None)
    assert owner._fid_close_hits(dense) == [(0, 12)]
    assert owner._fid_head_ids(dense) == [0]
    assert reads["n"] == 0

    # No logits and no pool on the result: read the scan the verify already ran.
    bare = SimpleNamespace(logits=None, predictions=[50, 70], candidates=None)
    logged = fidelity._ERROR_LOGGED
    fidelity._ERROR_LOGGED = True
    try:
        assert owner._fid_close_hits(bare) == []
        assert COUNTERS.counter_errors == 1
        assert owner._fid_close_hits(bare) == [(0, 3)]
    finally:
        fidelity._ERROR_LOGGED = logged
    assert reads["n"] == 2

    # The argmax scan cannot answer rank 2. Rank 1 is the prediction itself.
    plan.token_top = None

    def refused():
        raise AssertionError("candidates() without the top-8 buffer")

    plan.candidates = refused
    assert owner._fid_close_hits(SimpleNamespace(logits=None, predictions=[CLOSE_TOKEN], candidates=None)) == [(0, 1)]
    assert owner._fid_close_hits(SimpleNamespace(logits=None, predictions=[50], candidates=None)) == []
    # Present at rank 9 is the rank among the ids returned. Absent does not fire.
    owner._fid_close_rank = 9
    nine = [_pool(9, argmax=50)]
    assert owner._fid_close_hits(SimpleNamespace(logits=None, predictions=[50], candidates=nine)) == [(0, 9)]
    absent = SimpleNamespace(logits=None, predictions=[50], candidates=[([5.0, 4.0], [50, 51])])
    assert owner._fid_close_hits(absent) == []


def test_trigger_fires_only_inside_the_rank_threshold(monkeypatch, capsys):
    def run(rank, **env):
        _fid_env(monkeypatch, ESC_TRIGGER="close", **env)
        calls = {"n": 0}
        served = CLOSE_TOKEN if rank == 1 else 50
        pools = [_pool(rank, argmax=served)]

        def verify(tokens, position, candidates=False):
            calls["n"] += 1
            if calls["n"] == 1:
                return SimpleNamespace(logits=None, predictions=[served], candidates=pools)
            return SimpleNamespace(logits=None, predictions=[CLOSE_TOKEN], candidates=None)

        plan, pager = _miss_plan()
        owner = _owner(verify, plan)
        owner.fidelity_begin(thinking=True)
        got = owner.decode_batch(1)
        out = capsys.readouterr().out
        return calls["n"], got, _close_lines(out), pager

    calls, got, lines, pager = run(3)
    assert calls == 2 and got == [CLOSE_TOKEN] and len(lines) == 1
    assert lines[0]["rank"] == 3 and lines[0]["row"] == 0 and lines[0]["position"] == 10
    assert pager.loaded == [[(0, 9)]]

    calls, got, lines, pager = run(4)
    assert calls == 1 and got == [50] and lines == [] and pager.loaded == []

    calls, got, lines, _ = run(2, ESC_CLOSE_RANK=1)
    assert calls == 1 and got == [50] and lines == []

    calls, got, lines, _ = run(1, ESC_CLOSE_RANK=1)
    assert calls == 2 and got == [CLOSE_TOKEN] and lines[0]["rank"] == 1
    assert lines[0]["served"] == CLOSE_TOKEN and lines[0]["exact"] == CLOSE_TOKEN


def test_trigger_requires_reasoning_and_ignores_a_loop(monkeypatch, capsys):
    loop = list(range(16)) * 16

    def pass_once(thinking, tokens):
        _fid_env(monkeypatch, ESC_TRIGGER="close")
        calls = {"n": 0}
        seen = []

        def verify(tokens_in, position, candidates=False):
            calls["n"] += 1
            seen.append(bool(owner.base.trace.exact_active))
            return SimpleNamespace(logits=None, predictions=[50], candidates=[_pool(1)])

        plan, _ = _miss_plan()
        owner = _owner(verify, plan)
        if thinking is not None:
            owner.fidelity_begin(thinking=thinking)
        if tokens is not None:
            owner.tokens = list(tokens)
        owner.decode_batch(1)
        return calls["n"], seen, _close_lines(capsys.readouterr().out)

    assert pass_once(None, None)[0] == 1
    assert pass_once(False, None)[0] == 1
    calls, seen, lines = pass_once(True, loop)
    assert calls == 1 and seen == [False] and lines == []
    calls, seen, lines = pass_once(True, list(range(64)))
    assert calls == 2 and seen[0] is True and len(lines) == 1

    _fid_env(monkeypatch, ESC_TRIGGER="close")

    def verify(tokens, position, candidates=False):
        return SimpleNamespace(logits=None, predictions=[CLOSE_TOKEN], candidates=[_pool(1)])

    plan, pager = _miss_plan()
    owner = _owner(verify, plan)
    owner.fidelity_begin(thinking=True)
    assert owner.fidelity_tick(thinking_open=False, reasoning_tokens=10) is None
    owner.decode_batch(1)
    assert pager.loaded == []
    owner.fidelity_tick(thinking_open=True, reasoning_tokens=10)
    owner.decode_batch(1)
    assert pager.loaded == [[(0, 9)]]
    owner.reset()
    assert owner._fid_thinking_open is False
    owner._seeded, owner._latest_taps = True, _Taps()
    owner.decode_batch(1)
    assert len(pager.loaded) == 1


def test_flip_accounting_and_one_log_line_per_row(monkeypatch, capsys):
    _fid_env(monkeypatch, ESC_TRIGGER="close", ESC_RANKS=4, ESC_LOAD_S=1.25)
    bias_calls = _patch_bias(monkeypatch)
    reads = {"n": 0}
    pools = [
        _pool(2, argmax=50),
        _pool(1),
        _pool(5, argmax=7),
        ([1.0], [8]),
        ([1.0], [9]),
        ([1.0], [10]),
    ]

    def candidates():
        reads["n"] += 1
        return pools

    calls = {"n": 0}

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[50, CLOSE_TOKEN, 7, 8, 9, 10], candidates=None)
        return SimpleNamespace(logits=None, predictions=[CLOSE_TOKEN, CLOSE_TOKEN, 7, 8, 9, 10], candidates=None)

    plan, pager = _miss_plan(6)
    plan.candidates = candidates
    owner = _owner(verify, plan)
    owner.fidelity_begin(thinking=True)
    before = COUNTERS.as_dict()
    assert owner.decode_batch(6) == [CLOSE_TOKEN]
    assert calls["n"] == 2 and reads["n"] == 1
    assert bias_calls == []
    assert pager.seconds == [pytest.approx(1.25)]
    lines = _close_lines(capsys.readouterr().out)
    assert [line["row"] for line in lines] == [0, 1]
    assert lines[0] == {
        "event": "fid_close_trigger",
        "position": 10,
        "row": 0,
        "rank": 2,
        "served": 50,
        "exact": CLOSE_TOKEN,
    }
    assert lines[1]["position"] == 11 and lines[1]["rank"] == 1
    assert lines[1]["served"] == CLOSE_TOKEN and lines[1]["exact"] == CLOSE_TOKEN
    after = COUNTERS.as_dict()
    assert after["esc_close_triggers"] - before["esc_close_triggers"] == 2
    assert after["esc_close_flips"] - before["esc_close_flips"] == 1
    assert after["esc_close_served_closes"] - before["esc_close_served_closes"] == 1
    assert after["exact_replays"] - before["exact_replays"] == 1
    assert after["sample_replays"] - before["sample_replays"] == 0
    assert after["esc_passes"] - before["esc_passes"] == 0
    assert owner._last_exact["exact_reason"] == "close"


def test_replay_uses_esc_ranks_and_keeps_the_exact_result(monkeypatch, capsys):
    _fid_env(monkeypatch, ESC_TRIGGER="close", ESC_RANKS=4, ESC_LOAD_S=1.25)
    bias_calls = _patch_bias(monkeypatch)
    calls = {"n": 0}
    pools = [_pool(2, argmax=21)] + [([1.0], [70])] * 5

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[21, 22, 99, 98, 97, 96], candidates=pools)
        return SimpleNamespace(logits=None, predictions=[7, 22, 99, 50, 97, 96], candidates=None)

    true = [[[1, 2, 3, 100 + row, 200 + row, 6] for row in range(6)]]
    selected = [[[1, 2, 3, 4, 5, 6] for _ in range(6)]]
    plan, pager = _plan(true, selected)
    owner = _owner(verify, plan)
    owner.fidelity_begin(thinking=True)
    assert owner.decode_batch(6) == [7]
    assert calls["n"] == 2
    assert bias_calls == []
    assert pager.loaded == [[(0, 100), (0, 101), (0, 102)]]
    assert pager.seconds == [pytest.approx(1.25)]
    out = capsys.readouterr().out
    payload = _exact_lines(out)[0]
    assert payload["reason"] == "close"
    assert payload["ranks"] == 4
    assert payload["rows"] == [0, 1, 2]
    assert payload["replayed"] is True
    assert COUNTERS.sample_replays == 0
    assert COUNTERS.esc_passes == 0
    assert COUNTERS.esc_close_triggers == 1
    assert COUNTERS.esc_close_flips == 0
    assert _close_lines(out)[0]["served"] == 21
    assert _close_lines(out)[0]["exact"] == 7


def test_replay_log_records_a_non_flip(monkeypatch, capsys):
    _fid_env(monkeypatch, ESC_TRIGGER="close")
    calls = {"n": 0}

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        return SimpleNamespace(logits=None, predictions=[50], candidates=[_pool(2, argmax=50)])

    plan, _ = _miss_plan()
    owner = _owner(verify, plan)
    owner.fidelity_begin(thinking=True)
    assert owner.decode_batch(1) == [50]
    assert calls["n"] == 2
    line = _close_lines(capsys.readouterr().out)[0]
    assert line["served"] == 50 and line["exact"] == 50 and line["rank"] == 2
    assert COUNTERS.esc_close_triggers == 1
    assert COUNTERS.esc_close_flips == 0
    assert COUNTERS.esc_close_served_closes == 0


def test_skipped_replay_reports_the_served_token(monkeypatch, capsys):
    _fid_env(monkeypatch, ESC_TRIGGER="close")

    def verify(tokens, position, candidates=False):
        return SimpleNamespace(logits=None, predictions=[50], candidates=[_pool(2, argmax=50)])

    plan, pager = _plan([[[1, 2, 3, 4, 5, 6]]], [[[1, 2, 3, 4, 5, 6]]])
    owner = _owner(verify, plan)
    owner.fidelity_begin(thinking=True)
    assert owner.decode_batch(1) == [50]
    out = capsys.readouterr().out
    skipped = _exact_lines(out)[0]
    assert skipped["skipped"] == "already-exact" and skipped["replayed"] is False
    assert skipped["reason"] == "close"
    line = _close_lines(out)[0]
    assert line["served"] == 50 and line["exact"] == 50 and line["rank"] == 2
    assert COUNTERS.esc_close_triggers == 1
    assert COUNTERS.esc_close_flips == 0
    assert pager.loaded == []


def test_flags_off_and_count_match_defaults(monkeypatch, capsys):
    def once(trigger):
        if trigger is None:
            _fid_env(monkeypatch)
        else:
            _fid_env(monkeypatch, ESC_TRIGGER=trigger)
        calls = {"verify": 0, "pool": 0}

        def verify(tokens, position, candidates=False):
            calls["verify"] += 1
            assert owner.base.trace.exact_active is False
            return SimpleNamespace(logits=None, predictions=[CLOSE_TOKEN], candidates=None)

        def pool():
            calls["pool"] += 1
            raise AssertionError("pool read while the close trigger is off")

        plan, pager = _miss_plan()
        plan.candidates = pool
        plan.token_top = None
        owner = _owner(verify, plan)
        owner.fidelity_begin(thinking=True)
        assert owner.decode_batch(1) == [CLOSE_TOKEN]
        assert owner.base.trace.exact_active is False
        assert owner._last_exact is None
        assert pager.loaded == []
        assert getattr(owner.base.drive, "device_token_top", False) is False
        out = capsys.readouterr().out
        return out, calls, set(COUNTERS.as_dict())

    unset_out, unset_calls, unset_keys = once(None)
    count_out, count_calls, count_keys = once("count")
    nope_out, nope_calls, nope_keys = once("nope")
    assert unset_out == count_out == nope_out
    assert "fid_close_trigger" not in unset_out
    assert "EXACT_PASS" not in unset_out
    assert "fid_escalate" not in unset_out
    assert unset_calls == count_calls == nope_calls == {"verify": 1, "pool": 0}
    assert unset_keys == count_keys == nope_keys
    assert "esc_close_triggers" not in unset_keys


def test_close_replaces_the_count_window_and_both_keeps_it(monkeypatch, capsys):
    _fid_env(monkeypatch, ESCALATE=1, ESC_TRIGGER="close", ESC_AFTER=4, ESC_WINDOW=8)
    plan, _ = _miss_plan()
    owner = _owner(lambda *args, **kwargs: None, plan)
    owner.fidelity_begin(thinking=True)
    assert owner.fidelity_tick(thinking_open=True, reasoning_tokens=100) is None
    assert owner._fid_escalated is False
    assert owner.base.trace.exact_active is False
    assert "fid_escalate" not in capsys.readouterr().out

    _fid_env(monkeypatch, ESCALATE=1, ESC_TRIGGER="count", ESC_AFTER=4)
    plan, _ = _miss_plan()
    counted = _owner(lambda *args, **kwargs: None, plan)
    counted.fidelity_begin(thinking=True)
    assert counted.fidelity_tick(thinking_open=True, reasoning_tokens=4) == "open"
    assert counted._fid_escalated is True

    _fid_env(monkeypatch, ESCALATE=1, ESC_AFTER=4)
    plan, _ = _miss_plan()
    unset = _owner(lambda *args, **kwargs: None, plan)
    unset.fidelity_begin(thinking=True)
    assert unset.fidelity_tick(thinking_open=True, reasoning_tokens=4) == "open"

    _fid_env(monkeypatch, ESCALATE=1, ESC_TRIGGER="both", ESC_AFTER=1000, ESC_WINDOW=8)
    windows = COUNTERS.esc_windows
    calls = {"n": 0}

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[50], candidates=[_pool(2, argmax=50)])
        return SimpleNamespace(logits=None, predictions=[CLOSE_TOKEN], candidates=None)

    plan, _ = _miss_plan()
    both = _owner(verify, plan)
    both.fidelity_begin(thinking=True)
    assert both.fidelity_tick(thinking_open=True, reasoning_tokens=1) is None
    assert both._fid_escalated is False
    assert COUNTERS.esc_windows == windows
    assert both.decode_batch(1) == [CLOSE_TOKEN]
    assert calls["n"] == 2
    assert COUNTERS.esc_windows == windows
    assert both.fidelity_tick(thinking_open=True, reasoning_tokens=1000) == "open"
    assert both._fid_escalated is True
    out = capsys.readouterr().out
    assert _exact_lines(out)[-1]["reason"] == "close"
    assert COUNTERS.esc_windows == windows + 1
    assert COUNTERS.esc_close_triggers == 1


def test_open_window_does_not_replay_twice(monkeypatch, capsys):
    _fid_env(monkeypatch, ESCALATE=1, ESC_TRIGGER="both")
    calls = {"n": 0}
    sentinel = object()

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 1:
            plan._pair_prior = sentinel
            return SimpleNamespace(logits=None, predictions=[50], candidates=[_pool(2, argmax=50)])
        return SimpleNamespace(logits=None, predictions=[CLOSE_TOKEN], candidates=None)

    plan, _ = _miss_plan()
    owner = _owner(verify, plan)
    owner.fidelity_begin(thinking=True)
    owner._fid_escalated = True
    owner.base.trace.exact_active = True
    assert owner.decode_batch(1) == [CLOSE_TOKEN]
    assert calls["n"] == 2
    out = capsys.readouterr().out
    assert _exact_lines(out)[0]["reason"] == "escalate"
    close = _close_lines(out)[0]
    assert close["served"] == 50 and close["exact"] == CLOSE_TOKEN and close["rank"] == 2
    assert owner.base.trace.exact_active is True
    assert plan._pair_prior is sentinel
    assert COUNTERS.esc_close_triggers == 1
    assert COUNTERS.esc_close_flips == 1
    assert COUNTERS.esc_passes == 1
    assert COUNTERS.sample_replays == 0


def test_pair_snapshot_is_armed_for_the_pass_and_dropped_on_a_miss(monkeypatch):
    _fid_env(monkeypatch, ESC_TRIGGER="close")
    sentinel = object()
    seen = []

    def verify(tokens, position, candidates=False):
        seen.append((bool(owner.base.trace.exact_active), bool(owner.base.trace.exact_restore_pair)))
        plan._pair_prior = sentinel
        return SimpleNamespace(logits=None, predictions=[50], candidates=[_pool(4, argmax=50)])

    plan, _ = _miss_plan()
    owner = _owner(verify, plan)
    owner.fidelity_begin(thinking=True)
    owner.decode_batch(1)
    assert seen == [(True, False)]
    assert owner.base.trace.exact_active is False
    assert plan._pair_prior is None

    seen.clear()
    calls = {"n": 0}

    def replay(tokens, position, candidates=False):
        calls["n"] += 1
        seen.append((bool(owner.base.trace.exact_active), bool(owner.base.trace.exact_restore_pair)))
        plan._pair_prior = sentinel
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[50], candidates=[_pool(2, argmax=50)])
        return SimpleNamespace(logits=None, predictions=[CLOSE_TOKEN], candidates=None)

    plan, _ = _miss_plan()
    owner = _owner(replay, plan)
    owner.fidelity_begin(thinking=True)
    assert owner.decode_batch(1) == [CLOSE_TOKEN]
    assert seen == [(True, False), (True, True)]
    assert owner.base.trace.exact_active is False
    assert plan._pair_prior is None


def test_verify_failure_releases_the_snapshot(monkeypatch):
    _fid_env(monkeypatch, ESC_TRIGGER="close")
    sentinel = object()

    def verify(tokens, position, candidates=False):
        plan._pair_prior = sentinel
        raise RuntimeError("verify failed")

    plan, _ = _miss_plan()
    owner = _owner(verify, plan)
    owner.fidelity_begin(thinking=True)
    with pytest.raises(RuntimeError, match="verify failed"):
        owner.decode_batch(1)
    assert owner.base.poisoned is True
    assert owner.base.trace.exact_active is False
    assert plan._pair_prior is None
    assert owner._fid_close_armed is False


def test_sample_and_close_share_one_replay(monkeypatch, capsys):
    _fid_env(monkeypatch, ESC_TRIGGER="close", SAMPLE_EVERY=1, SAMPLE_RANKS=2, ESC_RANKS=4)
    calls = {"n": 0}
    seen = []

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        seen.append(bool(owner.base.trace.exact_active))
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[50], candidates=[_pool(2, argmax=50)])
        return SimpleNamespace(logits=None, predictions=[CLOSE_TOKEN], candidates=None)

    plan, pager = _miss_plan()
    owner = _owner(verify, plan)
    owner.fidelity_begin(thinking=True)
    assert owner.decode_batch(1) == [CLOSE_TOKEN]
    assert calls["n"] == 2
    assert seen == [True, True]
    assert owner.base.trace.exact_active is False
    payload = _exact_lines(capsys.readouterr().out)[0]
    assert payload["reason"] == "close"
    assert payload["ranks"] == 4
    assert COUNTERS.sample_replays == 0
    assert COUNTERS.esc_close_flips == 1
    assert pager.loaded == [[(0, 9)]]
