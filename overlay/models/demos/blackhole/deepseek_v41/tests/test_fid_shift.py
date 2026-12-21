"""Topic-shift warm-up: off path stays quiet, a switch alarms, a stable stream does not.

These tests exercise the prefetch queue with a fake module and with the module absent.
"""

import json
import os
import sys
from collections import deque

import pytest

from models.demos.blackhole.deepseek_v41.tt import fidelity
from models.demos.blackhole.deepseek_v41.tt.fid_shift import (
    ShiftDetector,
    TopicLibrary,
    act,
    observe_committed,
    reset_live,
    shift_enabled,
)
from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    COUNTERS,
    FidelityCounters,
    delta,
    stats_enabled,
)
from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

_PREFETCH = "models.demos.blackhole.deepseek_v41.tt.fid_prefetch"
_FID = "QWEN38_DS41_FID_"
_QKPV = "QWEN38_DS41_QKPV_NATIVE_N4"


def _clear_fid(monkeypatch):
    for key in list(os.environ):
        if key.startswith(_FID) or key == _QKPV:
            monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    _clear_fid(monkeypatch)
    saved = dict(COUNTERS.__dict__)
    logged = fidelity._ERROR_LOGGED
    reset_live()
    yield
    COUNTERS.__dict__.clear()
    COUNTERS.__dict__.update(saved)
    fidelity._ERROR_LOGGED = logged
    reset_live()


def _install_prefetch(monkeypatch, calls, accept=None):
    from types import ModuleType

    module = ModuleType(_PREFETCH)

    def enqueue_idle(layer, expert_ids, source, priority=0.0):
        calls.append((int(layer), list(expert_ids), source, priority))
        if accept is None:
            return len(expert_ids)
        return accept(layer, expert_ids)

    module.enqueue_idle = enqueue_idle
    monkeypatch.setitem(sys.modules, _PREFETCH, module)


def _row(peaks, experts=384):
    values = [0.0] * experts
    for expert, mass in peaks:
        values[expert] = mass
    return values


def _library():
    """Two topics, two layers. The new topic's mass sits on ids the switch has not used yet."""
    old = [_row([(1, 1.0)]), _row([(2, 1.0)])]
    new = [
        _row([(9, 0.50), (50, 0.10), (51, 0.10), (52, 0.10), (53, 0.10), (54, 0.10)]),
        _row([(8, 0.50), (60, 0.10), (61, 0.10), (62, 0.10), (63, 0.10), (64, 0.10)]),
    ]
    return TopicLibrary([old, new], threshold=0.6, reference=8, window=4, hot_n=1, cooldown=64)


def _detector(**kwargs):
    library = kwargs.pop("library", _library())
    settings = dict(reference=8, window=4, hot_n=1, cooldown=64, threshold=0.6, library=library, experts=384)
    settings.update(kwargs)
    return ShiftDetector(**settings)


def _feed(detector, stream):
    alarms = []
    for token in stream:
        event = detector.observe_token(token)
        if event is not None:
            alarms.append(event)
    return alarms


def _switch_stream():
    # Forty tokens of topic A, then topic B. One pick per layer.
    old = [[1], [2]]
    new = [[9], [8]]
    return [old] * 40 + [new] * 20


def test_off_path_does_not_observe_or_enqueue(monkeypatch):
    assert shift_enabled() is False
    assert stats_enabled() is False
    assert "shift_detected" not in FidelityCounters().as_dict()
    calls = []
    _install_prefetch(monkeypatch, calls)
    before = COUNTERS.as_dict()
    detector = _detector()
    assert observe_committed([[[1], [9]], [[2], [8]]], detector=detector) == []
    assert detector.seen == 0
    plan = type("Plan", (), {"prefill": False})()
    RowPlan._fid_observe(plan, [[[1]], [[2]]], [[[1]], [[2]]], None)
    assert detector.seen == 0
    assert calls == []
    assert COUNTERS.as_dict() == before
    assert COUNTERS.shift_detected == 0


def test_switch_fields_show_only_while_the_switch_is_on(monkeypatch):
    hidden = FidelityCounters().as_dict()
    assert "shift_enqueued" not in hidden
    assert "shift_last_token" not in delta(hidden, hidden)
    monkeypatch.setenv("QWEN38_DS41_FID_SHIFT", "1")
    assert shift_enabled() is True
    assert stats_enabled() is True
    shown = FidelityCounters().as_dict()
    for name in ("shift_detected", "shift_enqueued", "shift_no_prefetch", "shift_last_token"):
        assert shown[name] == 0
    after = FidelityCounters()
    after.shift_detected = 1
    after.shift_last_token = 42
    got = delta(FidelityCounters().as_dict(), after.as_dict())
    assert got["shift_detected"] == 1
    assert got["shift_last_token"] == 42
    quiet = delta(after.as_dict(), after.as_dict())
    assert quiet["shift_last_token"] == 0
    assert quiet["shift_detected"] == 0


def test_stable_stream_does_not_alarm():
    detector = _detector()
    alarms = _feed(detector, [[[1], [2]]] * 80)
    assert alarms == []
    assert COUNTERS.shift_detected == 0


def test_topic_switch_alarms_once_inside_the_recent_window():
    detector = _detector()
    alarms = _feed(detector, _switch_stream())
    assert [event["token"] for event in alarms] == [42]
    assert alarms[0]["score"] == pytest.approx(0.75)
    # The same stream with no cooldown keeps alarming while the score stays high.
    open_detector = _detector(cooldown=0)
    tokens = [event["token"] for event in _feed(open_detector, _switch_stream())]
    assert tokens == [42, 43, 44, 45, 46]


def test_library_picks_the_cluster_and_caps_the_nomination():
    library = _library()
    assert library.predict([[[1], [2]]] * 4) == 0
    assert library.predict([[[9], [8]]] * 4) == 1
    assert library.nominate(1, 0, {9}, 4) == [50, 51, 52, 53]
    assert library.nominate(1, 1, {8}, 2) == [60, 61]
    assert library.nominate(1, 0, set(), 0) == []


def test_enqueue_is_capped_at_k_per_layer(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_SHIFT", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_SHIFT_K", "4")
    calls = []
    _install_prefetch(monkeypatch, calls)
    detector = _detector()
    alarms = observe_committed(_rows(_switch_stream()), detector=detector)
    assert [event["token"] for event in alarms] == [42]
    assert len(calls) == 2
    for layer, ids, source, priority in calls:
        assert len(ids) <= 4
        assert source == "shift"
        assert priority == 0.0
    assert calls[0][0] == 0 and calls[0][1] == [50, 51, 52, 53]
    assert calls[1][0] == 1 and calls[1][1] == [60, 61, 62, 63]
    assert COUNTERS.shift_detected == 1
    assert COUNTERS.shift_enqueued == 8
    assert COUNTERS.shift_no_prefetch == 0
    assert COUNTERS.shift_last_token == 42
    # A smaller cap replaces the list; it does not add a second alarm.
    calls.clear()
    monkeypatch.setenv("QWEN38_DS41_FID_SHIFT_K", "2")
    detector = _detector()
    observe_committed(_rows(_switch_stream()), detector=detector)
    assert [len(ids) for _layer, ids, _source, _priority in calls] == [2, 2]
    assert calls[0][1] == [50, 51]
    assert calls[1][1] == [60, 61]


def test_layers_that_moved_are_enqueued_first(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_SHIFT", "1")
    calls = []
    _install_prefetch(monkeypatch, calls)
    detector = _detector()
    detector.layers = 2
    detector.window = 4
    detector.history = deque([[[9], [8]]] * 4)
    # Layer 1 lost more of its reference hot set, so its nomination goes in first.
    act(detector, {"token": 42, "score": 0.5, "per_layer": [0.1, 0.9]})
    assert [layer for layer, _ids, _source, _priority in calls] == [1, 0]
    assert calls[0][1] == [60, 61, 62, 63]
    assert calls[1][1] == [50, 51, 52, 53]


def test_missing_prefetch_counts_and_does_not_raise(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_SHIFT", "1")
    # A None entry in sys.modules simulates the absence of fid_prefetch.
    monkeypatch.setitem(sys.modules, _PREFETCH, None)
    detector = _detector()
    alarms = observe_committed(_rows(_switch_stream()), detector=detector)
    assert [event["token"] for event in alarms] == [42]
    assert COUNTERS.shift_detected == 1
    assert COUNTERS.shift_enqueued == 0
    assert COUNTERS.shift_no_prefetch == 1
    assert COUNTERS.shift_last_token == 42


def test_row_plan_hook_loads_the_library_and_stays_off_the_pick_path(monkeypatch, tmp_path):
    library = _library()
    body = {
        "threshold": library.threshold,
        "reference": library.reference,
        "window": library.window,
        "hot_n": library.hot_n,
        "cooldown": library.cooldown,
        "smoothing": library.smoothing,
        "prototypes": library.prototypes,
    }
    path = tmp_path / "library.json"
    path.write_text(json.dumps(body))
    monkeypatch.setenv("QWEN38_DS41_FID_SHIFT", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_SHIFT_LIBRARY", str(path))
    monkeypatch.setenv("QWEN38_DS41_FID_SHIFT_K", "4")
    calls = []
    _install_prefetch(monkeypatch, calls)
    plan = type("Plan", (), {"prefill": True})()
    before_rows = COUNTERS.committed_rows
    before_picks = COUNTERS.early_picks
    before_errors = COUNTERS.counter_errors
    for token in _switch_stream():
        RowPlan._fid_observe(plan, [[token[0]], [token[1]]], [[token[0]], [token[1]]], None)
    # Prefill still does not count slice mass. The hook only warms.
    assert COUNTERS.committed_rows == before_rows
    assert COUNTERS.early_picks == before_picks
    assert COUNTERS.counter_errors == before_errors
    assert COUNTERS.shift_detected == 1
    assert COUNTERS.shift_enqueued == 8
    assert calls[0][1] == [50, 51, 52, 53]
    assert calls[0][2] == "shift"


def test_accepted_count_is_what_the_queue_returns(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_SHIFT", "1")
    calls = []
    _install_prefetch(monkeypatch, calls, accept=lambda _layer, ids: 1 if ids else 0)
    observe_committed(_rows(_switch_stream()), detector=_detector())
    assert COUNTERS.shift_enqueued == 2
    assert all(len(ids) == 4 for _layer, ids, _source, _priority in calls)


def _rows(stream):
    """Transpose ``[token][layer][picks]`` into the row-plan shape ``[layer][row][picks]``."""
    layers = len(stream[0])
    return [[[token[layer][0]] for token in stream] for layer in range(layers)]
