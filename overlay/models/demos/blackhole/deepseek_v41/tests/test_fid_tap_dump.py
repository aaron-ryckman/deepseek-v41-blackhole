# SPDX-License-Identifier: Apache-2.0
"""CPU fakes for the prefill tap dump. The switch is off unless a test sets it."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, active_flags, visible_fields
from models.demos.blackhole.deepseek_v41.tt.tap_dump import (
    BYTES,
    SWITCH,
    install_prefill_observer,
    note_prefill_request,
    observe_prefill_pass,
    remember_tokens,
    reset_state,
    should_stash,
    stash_prefill_taps,
)

STATS = "QWEN38_DS41_FID_STATS"
NAMES = ("prefill_tap_tokens", "prefill_tap_bytes", "prefill_tap_passes", "prefill_tap_budget_stops")


@pytest.fixture(autouse=True)
def _switch_off(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(BYTES, raising=False)
    monkeypatch.delenv(STATS, raising=False)
    saved = dict(vars(COUNTERS))
    reset_state()
    yield
    vars(COUNTERS).clear()
    vars(COUNTERS).update(saved)
    reset_state()


def _plan(means, *, prefill=True, draft=True):
    kept = {}

    def keep(key, value):
        kept[key] = value
        return value

    plan = SimpleNamespace(
        prefill=prefill,
        device_draft=object() if draft else None,
        tap_means=list(means),
        keep=keep,
        kept=kept,
    )
    return plan


def _fake_ttnn(monkeypatch):
    fake = ModuleType("ttnn")

    def concat(items, dim=-1):
        return ("concat", dim, list(items))

    fake.concat = concat
    monkeypatch.setitem(sys.modules, "ttnn", fake)


def test_off_is_inert(tmp_path, monkeypatch):
    plan = _plan(["a", "b", "c"])
    plan.keep = lambda key, value: (_ for _ in ()).throw(AssertionError("keep"))
    assert should_stash(plan) is False
    assert stash_prefill_taps(plan) is None
    remember_tokens(plan, [1, 2, 3])
    assert not hasattr(plan, "_tap_dump_tokens")
    assert observe_prefill_pass(plan, 0, 2) is None
    note_prefill_request()
    trace = SimpleNamespace(prompt_pass_observer=None)
    install_prefill_observer(trace)
    assert trace.prompt_pass_observer is None
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setenv(SWITCH, "   ")
    assert should_stash(plan) is False
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setenv(STATS, "1")
    before = tuple(getattr(COUNTERS, name) for name in NAMES)
    observe_prefill_pass(plan, 0, 1)
    assert tuple(getattr(COUNTERS, name) for name in NAMES) == before
    for name in NAMES:
        assert name not in visible_fields()
    assert SWITCH not in active_flags()
    assert BYTES not in active_flags()


def test_visible_when_the_switch_is_on(monkeypatch, tmp_path):
    monkeypatch.setenv(SWITCH, str(tmp_path))
    monkeypatch.setenv(STATS, "1")
    assert set(NAMES) <= set(visible_fields())
    flags = active_flags()
    assert flags[SWITCH] == str(tmp_path)
    assert flags[BYTES] == str(8 * 1024 * 1024 * 1024)


def test_stash_keeps_the_three_means_on_prefill_only(monkeypatch, tmp_path):
    monkeypatch.setenv(SWITCH, str(tmp_path))
    _fake_ttnn(monkeypatch)
    means = ["layer37", "layer38", "layer39"]
    plan = _plan(means)
    saved = stash_prefill_taps(plan)
    assert saved == ("concat", -1, means)
    assert plan.kept["tap_dump"] == saved
    assert stash_prefill_taps(_plan(means, prefill=False)) is None
    assert stash_prefill_taps(_plan(means[:2])) is None
    assert stash_prefill_taps(_plan(means, draft=False)) is None
    assert "tap_dump" not in _plan(means, prefill=False).kept


def test_write_keeps_committed_rows_and_stops_at_the_budget(monkeypatch, tmp_path):
    monkeypatch.setenv(SWITCH, str(tmp_path))
    monkeypatch.setenv(STATS, "1")
    monkeypatch.setenv(BYTES, "32")
    width = 4
    raw = np.arange(1 * 1 * 4 * width, dtype=np.float32).reshape(1, 1, 4, width)
    plan = SimpleNamespace(store={"tap_dump": raw}, read=lambda value: value, prefill=True)
    remember_tokens(plan, [10, 11, 12, 13])
    note_prefill_request()
    path = observe_prefill_pass(plan, 100, 2)
    assert path == str(tmp_path / "tap-000000.npz")
    with np.load(path) as shard:
        assert shard["tokens"].tolist() == [10, 11]
        assert shard["positions"].tolist() == [100, 101]
        assert shard["taps"].dtype == np.float16
        assert shard["taps"].shape == (2, width)
        assert shard["taps"][0].tolist() == raw[0, 0, 0].astype(np.float16).tolist()
        assert int(shard["request"]) == 0
        assert 13 not in shard["tokens"].tolist()
    assert COUNTERS.prefill_tap_tokens == 2
    assert COUNTERS.prefill_tap_passes == 1
    assert COUNTERS.prefill_tap_bytes == 32
    assert COUNTERS.prefill_tap_budget_stops == 0
    refused = observe_prefill_pass(plan, 102, 2)
    assert refused is None
    assert list(tmp_path.glob("tap-*.npz")) == [tmp_path / "tap-000000.npz"]
    assert COUNTERS.prefill_tap_budget_stops == 1
    assert COUNTERS.prefill_tap_tokens == 2
    assert COUNTERS.prefill_tap_passes == 2


def test_requests_are_separate_and_stats_off_still_writes(monkeypatch, tmp_path):
    monkeypatch.setenv(SWITCH, str(tmp_path))
    raw = np.ones((2, 2), dtype=np.float32)
    plan = SimpleNamespace(store={"tap_dump": raw}, read=lambda value: value, prefill=True)
    remember_tokens(plan, [1, 2], encoder=True)
    assert not hasattr(plan, "_tap_dump_tokens")
    remember_tokens(plan, [4, 5])
    note_prefill_request()
    first = observe_prefill_pass(plan, 0, 2)
    note_prefill_request()
    second = observe_prefill_pass(plan, 0, 2)
    with np.load(first) as shard:
        assert int(shard["request"]) == 0
    with np.load(second) as shard:
        assert int(shard["request"]) == 1
        assert shard["tokens"].tolist() == [4, 5]
    assert COUNTERS.prefill_tap_tokens == 0
    trace = SimpleNamespace()
    install_prefill_observer(trace)
    assert trace.prompt_pass_observer is observe_prefill_pass


def test_missing_buffer_raises(monkeypatch, tmp_path):
    monkeypatch.setenv(SWITCH, str(tmp_path))
    plan = SimpleNamespace(store={}, prefill=True)
    remember_tokens(plan, [1])
    with pytest.raises(RuntimeError, match="did not keep"):
        observe_prefill_pass(plan, 0, 1)
