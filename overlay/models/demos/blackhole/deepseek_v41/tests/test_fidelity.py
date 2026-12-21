"""Fidelity counters: rank weights, row observation, and request deltas."""

import os

import pytest

from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    COUNTERS,
    RANK_WEIGHTS,
    EscalationPolicy,
    FidelityCounters,
    active_flags,
    delta,
    env_float,
    env_int,
    env_on,
    env_str,
    gates_enabled,
    pick_weight,
    stats_enabled,
)

_FID = "QWEN38_DS41_FID_"
_QKPV = "QWEN38_DS41_QKPV_NATIVE_N4"


def _clear_fid(monkeypatch):
    for key in list(os.environ):
        if key.startswith(_FID) or key == _QKPV:
            monkeypatch.delenv(key, raising=False)


def test_singleton_starts_at_zero():
    assert isinstance(COUNTERS, FidelityCounters)
    assert COUNTERS.as_dict() == FidelityCounters().as_dict()
    assert COUNTERS.early_mass == 0.0 and COUNTERS.wait_ms == 0.0 and COUNTERS.exact_ms == 0.0
    assert COUNTERS.passes == 0 and COUNTERS.counter_errors == 0


def test_env_helpers_read_on_each_call(monkeypatch):
    monkeypatch.delenv("QWEN38_DS41_FID_STATS", raising=False)
    assert env_on("QWEN38_DS41_FID_STATS") is False
    assert env_str("QWEN38_DS41_FID_EVICT", "off") == "off"
    assert env_int("QWEN38_DS41_FID_SAMPLE_EVERY", 0) == 0
    assert env_float("QWEN38_DS41_FID_WAIT_MS", 0.0) == 0.0
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    monkeypatch.setenv("QWEN38_DS41_FID_SAMPLE_EVERY", "8")
    monkeypatch.setenv("QWEN38_DS41_FID_WAIT_MS", "4.5")
    assert env_on("QWEN38_DS41_FID_STATS") is True
    assert env_on("QWEN38_DS41_FID_PRIORITY") is False
    assert env_str("QWEN38_DS41_FID_EVICT", "off") == "gate"
    assert env_int("QWEN38_DS41_FID_SAMPLE_EVERY", 0) == 8
    assert env_float("QWEN38_DS41_FID_WAIT_MS", 0.0) == pytest.approx(4.5)
    monkeypatch.setenv("QWEN38_DS41_FID_SAMPLE_EVERY", "")
    monkeypatch.setenv("QWEN38_DS41_FID_WAIT_MS", "")
    assert env_int("QWEN38_DS41_FID_SAMPLE_EVERY", 3) == 3
    assert env_float("QWEN38_DS41_FID_WAIT_MS", 1.0) == 1.0


def test_stats_follow_the_fidelity_flags(monkeypatch):
    _clear_fid(monkeypatch)
    assert stats_enabled() is False
    assert gates_enabled() is False
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    assert stats_enabled() is True
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "0")
    assert stats_enabled() is False
    for value in ("", "off"):
        monkeypatch.setenv("QWEN38_DS41_FID_EVICT", value)
        assert stats_enabled() is False
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    assert stats_enabled() is True
    monkeypatch.delenv("QWEN38_DS41_FID_EVICT")
    monkeypatch.setenv("QWEN38_DS41_FID_PRIORITY", "1")
    assert stats_enabled() is True
    monkeypatch.delenv("QWEN38_DS41_FID_PRIORITY")
    monkeypatch.setenv("QWEN38_DS41_FID_ESCALATE", "1")
    assert stats_enabled() is True
    monkeypatch.delenv("QWEN38_DS41_FID_ESCALATE")
    monkeypatch.setenv("QWEN38_DS41_FID_SAMPLE_EVERY", "0")
    assert stats_enabled() is False
    monkeypatch.setenv("QWEN38_DS41_FID_SAMPLE_EVERY", "4")
    assert stats_enabled() is True
    monkeypatch.delenv("QWEN38_DS41_FID_SAMPLE_EVERY")
    monkeypatch.setenv("QWEN38_DS41_FID_GATES", "1")
    assert stats_enabled() is True
    assert gates_enabled() is True


def test_pick_weight_normalizes_and_falls_back_to_the_rank_table():
    assert RANK_WEIGHTS == (0.2809, 0.2003, 0.1588, 0.1342, 0.1183, 0.1075)
    for rank, weight in enumerate(RANK_WEIGHTS):
        assert pick_weight(None, 2, 4, rank) == weight
    # Device gate weights sum to the route scale, 1.5, not to 1.
    weights = [[[0.75, 0.30, 0.15, 0.12, 0.10, 0.08]]]
    assert sum(weights[0][0]) == pytest.approx(1.5)
    assert pick_weight(weights, 0, 0, 0) == pytest.approx(0.5)
    assert pick_weight(weights, 0, 0, 5) == pytest.approx(0.08 / 1.5)
    assert pick_weight([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], 0, 0, 1) == RANK_WEIGHTS[1]


def test_observe_rows_counts_an_early_miss_and_a_late_miss():
    # Early layer: rank 0 is sliced, and rank 2 repeats the rank-1 expert.
    # Late layer: rank 0 is missing and counts as a zero, not a slice.
    true_rows = [
        [[10, 11, 11, 12, 13, 14]],
        [[20, 21, 22, 23, 24, 25]],
    ]
    selected_rows = [
        [[11, 12, 13, 14, 15, 16]],
        [[21, 22, 23, 24, 25, 26]],
    ]
    counters = FidelityCounters()
    counters.observe_rows(true_rows, selected_rows, weights=None, late=[False, True])
    expected = FidelityCounters().as_dict()
    expected.update(
        committed_rows=1,
        early_picks=5,
        early_mass=RANK_WEIGHTS[0] + RANK_WEIGHTS[1] + RANK_WEIGHTS[3] + RANK_WEIGHTS[4] + RANK_WEIGHTS[5],
        slice_picks=1,
        slice_picks_r1=1,
        slice_mass=RANK_WEIGHTS[0],
        zero_picks=1,
        zero_mass=RANK_WEIGHTS[0],
    )
    got = counters.as_dict()
    assert set(got) == set(expected)
    for name, value in expected.items():
        if isinstance(value, float):
            assert got[name] == pytest.approx(value), name
        else:
            assert got[name] == value, name


def test_observe_rows_uses_normalized_gate_weights():
    true_rows = [[[1, 2, 3, 4, 5, 6]]]
    selected_rows = [[[2, 3, 4, 5, 6, 7]]]
    weights = [[[0.75, 0.15, 0.15, 0.15, 0.15, 0.15]]]
    counters = FidelityCounters()
    counters.observe_rows(true_rows, selected_rows, weights=weights, late=[False])
    assert counters.committed_rows == 1
    assert counters.early_picks == 6
    assert counters.slice_picks == 1 and counters.slice_picks_r1 == 1
    assert counters.slice_mass == pytest.approx(0.5)
    assert counters.early_mass == pytest.approx(1.0)
    assert counters.zero_picks == 0


def test_delta_ratios_and_zero_division(monkeypatch):
    _clear_fid(monkeypatch)
    empty = delta(FidelityCounters().as_dict(), FidelityCounters().as_dict())
    for name in (
        "slice_mass_frac",
        "slice_picks_per_token",
        "slice_mass_per_token",
        "loads_per_token",
        "exact_flip_rate",
        "wait_ms_per_pass",
    ):
        assert empty[name] is None, name
    assert empty["flags"][_QKPV] == ""
    assert "QWEN38_DS41_FID_STATS" not in empty["flags"]

    before = FidelityCounters()
    after = FidelityCounters()
    before.add(early_mass=2.0, slice_mass=0.5, slice_picks=1, committed_rows=3, passes=1, exact_rows=2)
    after.add(
        early_mass=4.0,
        slice_mass=1.5,
        slice_picks=5,
        committed_rows=7,
        passes=3,
        loads_completed=8,
        wait_ms=10.0,
        exact_flips=1,
        exact_rows=2,
    )
    got = delta(before.as_dict(), after.as_dict())
    assert got["slice_mass"] == pytest.approx(1.0)
    assert got["early_mass"] == pytest.approx(2.0)
    assert got["slice_mass_frac"] == pytest.approx(0.5)
    assert got["slice_picks_per_token"] == pytest.approx(4 / 4)
    assert got["slice_mass_per_token"] == pytest.approx(1.0 / 4)
    assert got["loads_per_token"] == pytest.approx(8 / 4)
    assert got["wait_ms_per_pass"] == pytest.approx(10.0 / 2)
    assert got["exact_flip_rate"] is None  # exact_rows delta is 0
    assert type(got["passes"]) is int and got["passes"] == 2
    assert type(got["slice_mass"]) is float

    flat = FidelityCounters()
    flat.add(slice_picks=4, exact_flips=2)
    stuck = delta(flat.as_dict(), flat.as_dict())
    assert stuck["slice_picks_per_token"] is None
    assert stuck["exact_flip_rate"] is None

    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    monkeypatch.setenv(_QKPV, "1")
    flagged = delta(FidelityCounters().as_dict(), FidelityCounters().as_dict())
    assert flagged["flags"]["QWEN38_DS41_FID_STATS"] == "1"
    assert flagged["flags"][_QKPV] == "1"
    assert delta(None, {}) is None
    assert delta({}, None) is None


def test_escalation_policy_is_a_stub():
    policy = EscalationPolicy()
    assert policy.begin(True) is None
    assert policy.begin(False) is None
    assert policy.update(True, 10, [1, 2, 3], 0.0) is None


def test_active_flags_lists_only_what_is_set(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    flags = active_flags()
    assert flags["QWEN38_DS41_FID_EVICT"] == "gate"
    assert flags[_QKPV] == ""
    assert all(key.startswith(_FID) or key == _QKPV for key in flags)
