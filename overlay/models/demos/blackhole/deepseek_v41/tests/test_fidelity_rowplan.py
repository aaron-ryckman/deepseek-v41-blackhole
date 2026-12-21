"""Decode commit and flush update fidelity counters only when stats are on.

The plan is a stub: the same bound-method shape the exact-pass tests use for an
owner. No device, and no new log line while the flags are unset.
"""

import copy
import os

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt import fidelity
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, RANK_WEIGHTS
from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

_FID = "QWEN38_DS41_FID_"
_QKPV = "QWEN38_DS41_QKPV_NATIVE_N4"

TRUE = [
    [[10, 11, 11, 12, 13, 14]],
    [[20, 21, 22, 23, 24, 25]],
]
SELECTED = [
    [[11, 12, 13, 14, 15, 16]],
    [[21, 22, 23, 24, 25, 26]],
]
# Rank 0 is 0.75 / 1.5 = 0.5. The other five ranks share the rest.
GATE_ROW = [0.75, 0.15, 0.15, 0.15, 0.15, 0.15]


def _clear_fid(monkeypatch):
    for key in list(os.environ):
        if key.startswith(_FID) or key == _QKPV:
            monkeypatch.delenv(key, raising=False)
    for key in ("QWEN38_DS41_FINISH_PIPE", "QWEN38_DS41_HOST_PIPE", "QWEN38_DS41_ROUTE_PIPE"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def isolated_counters(monkeypatch):
    _clear_fid(monkeypatch)
    before = COUNTERS.as_dict()
    logged = fidelity._ERROR_LOGGED
    yield
    for name, value in before.items():
        setattr(COUNTERS, name, value)
    fidelity._ERROR_LOGGED = logged


def _plan():
    calls = []

    def end_token_rows(true, selected, *, prompt=False, weights=None):
        calls.append(dict(true=true, selected=selected, prompt=prompt, weights=weights))
        return {"substitutions": 1, "background_enqueued": 0}

    from types import SimpleNamespace

    pager = SimpleNamespace(
        end_token_rows=end_token_rows,
        _maps=[[[0] * 32], [[0] * 96]],
        publication_mode="boundary",
    )
    plan = SimpleNamespace(
        prefill=False,
        rows=2,
        cards=SimpleNamespace(commit=lambda consumed: None),
        feed_picks=False,
        position=3,
        drive=SimpleNamespace(next_position=0),
        pager=pager,
        true=copy.deepcopy(TRUE),
        selected_picks=copy.deepcopy(SELECTED),
        _raw_routes=None,
        _raw_weights=None,
        _pending_rows=None,
        layers=2,
        calls=calls,
        booked=[],
    )
    plan.book_routes = lambda rows, layers, rolling: plan.booked.append((rows, layers, rolling))
    for name in (
        "commit",
        "flush_pending_rows",
        "_pipe_token_end",
        "_fid_observe",
        "_fid_late",
        "_fid_slice_weights",
        "_fid_read_weights",
        "_fid_offer_hidden",
        "_defer_hidden",
        "row_misses",
    ):
        setattr(plan, name, getattr(RowPlan, name).__get__(plan))
    return plan


def _early_mass():
    return RANK_WEIGHTS[0] + RANK_WEIGHTS[1] + RANK_WEIGHTS[3] + RANK_WEIGHTS[4] + RANK_WEIGHTS[5]


def test_commit_is_quiet_when_stats_are_off(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("observe must not run")

    monkeypatch.setattr(COUNTERS, "observe_rows", boom)
    before = COUNTERS.as_dict()
    plan = _plan()
    stats = plan.commit(1)
    assert stats["substitutions"] == 1
    assert plan.calls == [
        dict(true=plan.true, selected=plan.selected_picks, prompt=False, weights=None)
    ]
    assert plan.drive.next_position == 4
    assert COUNTERS.as_dict() == before
    assert plan._pending_rows is None


def test_commit_counts_a_decode_pass_when_stats_are_on(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    before = COUNTERS.as_dict()
    plan = _plan()
    plan.commit(1)
    assert plan.calls[0]["weights"] is None
    assert plan._fid_late_layers == [False, True]
    assert COUNTERS.committed_rows == before["committed_rows"] + 1
    assert COUNTERS.early_picks == before["early_picks"] + 5
    assert COUNTERS.slice_picks == before["slice_picks"] + 1
    assert COUNTERS.slice_picks_r1 == before["slice_picks_r1"] + 1
    assert COUNTERS.zero_picks == before["zero_picks"] + 1
    assert COUNTERS.early_mass == pytest.approx(before["early_mass"] + _early_mass())
    assert COUNTERS.slice_mass == pytest.approx(before["slice_mass"] + RANK_WEIGHTS[0])
    assert COUNTERS.zero_mass == pytest.approx(before["zero_mass"] + RANK_WEIGHTS[0])
    assert COUNTERS.counter_errors == before["counter_errors"]


def test_commit_uses_normalized_gate_weights(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    before = COUNTERS.as_dict()
    plan = _plan()
    plan._raw_weights = [[list(GATE_ROW)], [list(GATE_ROW)]]
    plan.commit(1)
    assert plan.calls[0]["weights"] == [[list(GATE_ROW)], [list(GATE_ROW)]]
    # Rank-0 miss is 0.75 / 1.5. The duplicate rank is skipped, so early mass is 0.9.
    assert COUNTERS.slice_mass == pytest.approx(before["slice_mass"] + 0.5)
    assert COUNTERS.early_mass == pytest.approx(before["early_mass"] + 0.9)
    assert COUNTERS.zero_mass == pytest.approx(before["zero_mass"] + 0.5)
    assert COUNTERS.slice_picks == before["slice_picks"] + 1


def test_prefill_does_not_observe_or_pass_weights(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    before = COUNTERS.as_dict()
    plan = _plan()
    plan.prefill = True
    plan.feed_picks = True
    plan._raw_weights = [[list(GATE_ROW)], [list(GATE_ROW)]]
    plan.commit(1)
    assert plan.calls == [
        dict(true=plan.true, selected=plan.selected_picks, prompt=True, weights=None)
    ]
    assert COUNTERS.as_dict() == before


def test_old_two_tuple_flushes_without_weights():
    before = COUNTERS.as_dict()
    plan = _plan()
    plan._pending_rows = (plan.true, plan.selected_picks)
    plan.flush_pending_rows()
    assert plan._pending_rows is None
    assert plan.calls == [
        dict(true=plan.true, selected=plan.selected_picks, prompt=False, weights=None)
    ]
    assert COUNTERS.as_dict() == before


def test_old_two_tuple_counts_when_stats_are_on(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    before = COUNTERS.as_dict()
    plan = _plan()
    plan._pending_rows = (plan.true, plan.selected_picks)
    plan.flush_pending_rows()
    assert plan.calls[0]["weights"] is None
    assert COUNTERS.committed_rows == before["committed_rows"] + 1
    assert COUNTERS.slice_picks_r1 == before["slice_picks_r1"] + 1
    assert COUNTERS.zero_picks == before["zero_picks"] + 1


def test_old_routes_tuple_flushes_without_weights(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    before = COUNTERS.as_dict()
    plan = _plan()
    plan._pending_rows = ("routes", "RAW", 1)
    plan.flush_pending_rows()
    assert plan.booked == [("RAW", 2, False)]
    assert plan.calls[0]["weights"] is None
    assert plan.calls[0]["prompt"] is False
    assert COUNTERS.committed_rows == before["committed_rows"] + 1


def test_routes_pending_slices_weights_to_consumed(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    before = COUNTERS.as_dict()
    plan = _plan()
    raw_weights = [
        [list(GATE_ROW), [9.0] * 6],
        [list(GATE_ROW), [8.0] * 6],
    ]
    plan._pending_rows = ("routes", "RAW", 1, raw_weights)
    plan.flush_pending_rows()
    assert plan.calls[0]["weights"] == [[list(GATE_ROW)], [list(GATE_ROW)]]
    assert COUNTERS.committed_rows == before["committed_rows"] + 1
    assert COUNTERS.slice_mass == pytest.approx(before["slice_mass"] + 0.5)


def test_finish_pipe_defers_until_flush(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FINISH_PIPE", "1")
    monkeypatch.setenv("QWEN38_DS41_HOST_PIPE", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    before = COUNTERS.as_dict()
    plan = _plan()
    plan._raw_weights = [[list(GATE_ROW), [9.0] * 6], [list(GATE_ROW), [8.0] * 6]]
    held_weights = plan._raw_weights
    stats = plan.commit(1)
    assert plan.calls == []
    assert COUNTERS.as_dict() == before
    assert stats["substitutions"] == plan.row_misses(1)
    assert plan._pending_rows[0] == plan.true
    assert plan._pending_rows[1] == plan.selected_picks
    assert plan._pending_rows[2] == [[list(GATE_ROW)], [list(GATE_ROW)]]
    # A later host copy replaces the attribute. The deferred rows keep the sliced list.
    plan._raw_weights = [[[0.0] * 6], [[0.0] * 6]]
    assert plan._pending_rows[2][0][0][0] == pytest.approx(0.75)
    assert held_weights[0][0][0] == pytest.approx(0.75)
    plan.flush_pending_rows()
    assert plan.calls[0]["weights"] == [[list(GATE_ROW)], [list(GATE_ROW)]]
    assert COUNTERS.slice_mass == pytest.approx(before["slice_mass"] + 0.5)
    assert COUNTERS.committed_rows == before["committed_rows"] + 1


def test_route_defer_keeps_the_weight_list(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FINISH_PIPE", "1")
    monkeypatch.setenv("QWEN38_DS41_HOST_PIPE", "1")
    plan = _plan()
    weights = [[list(GATE_ROW)], [list(GATE_ROW)]]
    plan._raw_routes = "RAW"
    plan._raw_weights = weights
    plan.commit(1)
    assert plan.calls == []
    assert plan._raw_routes is None
    assert plan._pending_rows[:3] == ("routes", "RAW", 1)
    assert plan._pending_rows[3] is weights
    plan._raw_weights = None
    assert plan._pending_rows[3] is weights


def test_observe_error_is_logged_once_and_token_end_still_runs(monkeypatch, capsys):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    fidelity._ERROR_LOGGED = False

    def boom(*args, **kwargs):
        raise RuntimeError("counter failed")

    monkeypatch.setattr(COUNTERS, "observe_rows", boom)
    before = COUNTERS.counter_errors
    plan = _plan()
    plan.commit(1)
    plan.commit(1)
    assert len(plan.calls) == 2
    assert COUNTERS.counter_errors == before + 2
    err = capsys.readouterr().out
    assert err.count('{"event": "fid_error", "where": "observe"}') == 1


def test_read_weights_skips_the_device_unless_gates_are_on():
    def refuse(value):
        raise AssertionError("device read")

    from types import SimpleNamespace

    plan = SimpleNamespace(store={"route_weights": object()}, read=refuse)
    RowPlan._fid_read_weights(plan)
    assert not hasattr(plan, "_raw_weights")


def test_read_weights_missing_key_is_none(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_GATES", "1")

    def refuse(value):
        raise AssertionError("device read")

    plan = _plan()
    # _plan sets _raw_weights to None. The missing-key path must assign None, not keep a stale list.
    plan._raw_weights = [[list(GATE_ROW)]]
    plan.store = {}
    plan.read = refuse
    plan._fid_read_weights()
    assert plan._raw_weights is None


def test_read_weights_reshapes_to_layers_rows_ranks(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_GATES", "1")
    raw = torch.arange(12, dtype=torch.float32)
    plan = _plan()
    plan.rows = 1
    plan.store = {"route_weights": raw}
    plan.read = lambda value: value
    plan._fid_read_weights()
    assert plan._raw_weights == raw.reshape(2, 1, 6).tolist()
