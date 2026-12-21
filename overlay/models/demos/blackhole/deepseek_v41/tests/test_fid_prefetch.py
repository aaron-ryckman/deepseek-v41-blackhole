"""Idle prefetch copies only when the pager has no demanded load.

The switch is off unless a test sets QWEN38_DS41_FID_PREFETCH=idle. Off mode
accepts nothing and the pager's demand path is the one the other tests cover.
"""

import os
from time import sleep

import pytest

from models.demos.blackhole.deepseek_v41.tests.test_zero_stall_pager import make, picks, true
from models.demos.blackhole.deepseek_v41.tt import fid_prefetch as pref
from models.demos.blackhole.deepseek_v41.tt.fid_prefetch import (
    HistoryAhead,
    drain_idle,
    enqueue_idle,
    has_idle,
    note_demand,
    note_evicted,
    note_installed,
    note_step,
    note_wasted,
    reset_idle,
)
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, stats_enabled

_PREFETCH_COUNTERS = (
    "prefetch_enqueued",
    "prefetch_issued",
    "prefetch_hits",
    "prefetch_wasted",
    "prefetch_dropped",
)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for key in list(os.environ):
        if key.startswith("QWEN38_DS41_FID_") or key == "QWEN38_DS41_QKPV_NATIVE_N4":
            monkeypatch.delenv(key, raising=False)
    reset_idle()
    before = {name: getattr(COUNTERS, name) for name in _PREFETCH_COUNTERS}
    yield
    reset_idle()
    for name, value in before.items():
        setattr(COUNTERS, name, value)


def _count(name):
    return getattr(COUNTERS, name)


def _residents(backend):
    return {expert for owner in backend.slot_ids for expert in owner if expert is not None}


def _staged(pager):
    found = set()
    with pager._condition:
        for owners in pager._prefetch_staged.values():
            for _owner, (_slot, expert) in owners.items():
                found.add(expert)
    return found


def _wait_for(predicate, timeout=3.0):
    deadline = timeout
    waited = 0.0
    while waited < deadline:
        if predicate():
            return True
        sleep(0.02)
        waited += 0.02
    return False


def _stop(backend, pager):
    backend.allow_write.set()
    try:
        if pager._running:
            pager.abandon_token()
    except Exception:
        pass
    try:
        pager.close()
    except Exception:
        with pager._condition:
            pager._poisoned = True
            pager._closing = True
            pager._queue.clear()
            pager._condition.notify_all()
        pager._worker.join(2)


def _prime(pager):
    """One resident token. History then names only pages that are already in."""
    pager.begin_token()
    stats = pager.end_token(picks(), picks())
    assert stats["background_enqueued"] == 0
    return stats


def _freeze(pager):
    for layer, backend in enumerate(pager.backends):
        pager._heats[layer] = {
            expert: (5.0, pager._clock) for expert in _residents(backend)
        }


def _idle(monkeypatch, budget="2"):
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH", "idle")
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_BUDGET", budget)


def test_off_path_accepts_nothing_and_does_not_count():
    before = {name: _count(name) for name in _PREFETCH_COUNTERS}
    assert enqueue_idle(0, [1, 2, 3], "history", 1.0) == 0
    assert drain_idle(4) == []
    assert has_idle() is False
    assert note_step() == 0
    note_installed(0, 1)
    assert note_demand(0, 1) is False
    assert note_evicted(0, 1) is False
    assert note_wasted(0, 1) is False
    assert {name: _count(name) for name in _PREFETCH_COUNTERS} == before
    assert stats_enabled() is False


def test_pager_off_path_still_queues_demands_and_issues_no_prefetch():
    backend, pager = make()
    try:
        before = {name: _count(name) for name in _PREFETCH_COUNTERS}
        pager.begin_token()
        result = pager.end_token(true(), picks())
        assert result["background_enqueued"] == 4
        pager.quiesce()
        assert pager._fid_prefetch is False
        assert pager._history is None
        assert pager._prefetch_staged == {}
        assert {name: _count(name) for name in _PREFETCH_COUNTERS} == before
    finally:
        _stop(backend, pager)


def test_flag_is_read_at_pager_construction(monkeypatch):
    backend, pager = make()
    try:
        monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH", "idle")
        assert enqueue_idle(0, [50], "history", 1.0) == 1
        pager.begin_token()
        result = pager.end_token(true(), picks())
        assert result["background_enqueued"] == 4
        pager.quiesce()
        sleep(0.2)
        assert pager._fid_prefetch is False
        assert _count("prefetch_issued") == 0
        assert _staged(pager) == set()
    finally:
        _stop(backend, pager)


def test_does_not_issue_while_a_demand_is_pending(monkeypatch):
    _idle(monkeypatch)
    backend, pager = make()
    backend.allow_write.clear()
    try:
        pager.begin_token()
        result = pager.end_token(true(), picks())
        assert result["background_enqueued"] == 4
        assert backend.write_started.wait(2)
        assert enqueue_idle(0, [50], "history", 1.0) == 1
        sleep(0.25)
        assert _count("prefetch_issued") == 0
        assert _staged(pager) == set()
        backend.allow_write.set()
        pager.quiesce()
        sleep(0.25)
        # The demand sits in _ready until the next boundary, so the queue is not idle.
        assert pager._outstanding
        assert _count("prefetch_issued") == 0
        assert 50 not in _residents(backend)
    finally:
        _stop(backend, pager)


def test_an_in_flight_prefetch_does_not_start_a_second_page(monkeypatch):
    """One copy cannot be cancelled. A demand that arrives during it is next."""
    _idle(monkeypatch, budget="2")
    backend, pager = make()
    try:
        _prime(pager)
        pager.begin_token()
        backend.allow_write.clear()
        backend.write_started.clear()
        assert enqueue_idle(0, [350], "history", 5.0) == 1
        assert enqueue_idle(0, [250], "history", 4.0) == 1
        assert backend.write_started.wait(2)
        sleep(0.15)
        assert _count("prefetch_issued") == 1
        result = pager.end_token(true(), picks())
        # The prime token warmed owner 0, so that owner's miss stays under the heat gate.
        # The other three owners still queue a demand while this one prefetch copy is in flight.
        assert result["background_enqueued"] == 3
        sleep(0.15)
        assert _count("prefetch_issued") == 1
        backend.allow_write.set()
        pager.quiesce()
        assert _count("prefetch_issued") == 1
        assert _staged(pager) == set()
        with pager._condition:
            ready = [expert for _owner, _slot, expert in pager._ready.get(0, ())]
        assert 320 in ready
        assert 350 not in ready
    finally:
        _stop(backend, pager)


def test_budget_stops_after_two_pages_until_the_next_step(monkeypatch):
    _idle(monkeypatch, budget="2")
    backend, pager = make()
    try:
        _prime(pager)
        assert enqueue_idle(0, [350], "history", 5.0) == 1
        assert enqueue_idle(0, [250], "history", 4.0) == 1
        assert enqueue_idle(0, [150], "history", 3.0) == 1
        assert enqueue_idle(0, [50], "history", 2.0) == 1
        assert _wait_for(lambda: _count("prefetch_issued") >= 2 and _staged(pager) == {350, 250})
        sleep(0.3)
        assert _count("prefetch_issued") == 2
        assert _staged(pager) == {350, 250}
        assert pager.loads_completed == 0
        with pref._LOCK:
            waiting = {item[4] for item in pref._items}
        assert waiting == {150, 50}
    finally:
        _stop(backend, pager)


def test_last_step_pages_are_not_prefetch_victims(monkeypatch):
    _idle(monkeypatch)
    backend, pager = make()
    try:
        _prime(pager)
        before = _residents(backend)
        with pager._condition:
            pager._used_last[0] = set(before)
        assert enqueue_idle(0, [50], "history", 1.0) == 1
        assert _wait_for(lambda: _count("prefetch_wasted") >= 1 and _count("prefetch_issued") >= 1)
        sleep(0.2)
        assert _count("prefetch_issued") == 1
        assert _staged(pager) == set()
        assert _residents(backend) == before
        assert 50 not in _residents(backend)
    finally:
        _stop(backend, pager)


def test_published_prefetch_keeps_pins_and_counts_a_later_demand(monkeypatch):
    _idle(monkeypatch)
    backend, pager = make()
    try:
        _prime(pager)
        pager._fid_pins.add((0, 7))
        assert enqueue_idle(0, [50], "history", 3.0) == 1
        assert _wait_for(lambda: 50 in _staged(pager))
        assert pager.loads_completed == 0
        stats = pager.begin_token()
        assert stats["published"] == 1
        resident = _residents(backend)
        assert 50 in resident
        for expert in (1, 2, 3, 4, 5, 6, 7):
            assert expert in resident
        assert _count("prefetch_hits") == 0
        pager.end_token([[50, 2, 3, 4, 5, 6]], [[50, 2, 3, 4, 5, 6]])
        assert _count("prefetch_hits") == 1
        assert _count("prefetch_wasted") == 0
    finally:
        _stop(backend, pager)


def test_evicting_a_live_prefetch_before_demand_counts_waste(monkeypatch):
    _idle(monkeypatch)
    backend, pager = make()
    try:
        _prime(pager)
        pager._fid_pins.add((0, 7))
        assert enqueue_idle(0, [50], "history", 3.0) == 1
        assert _wait_for(lambda: 50 in _staged(pager))
        pager.begin_token()
        assert 50 in _residents(backend)
        pager.end_token(true(), picks())
        pager.quiesce()
        pager.begin_token()
        assert 50 not in _residents(backend)
        assert 7 in _residents(backend)
        assert _count("prefetch_hits") == 0
        assert _count("prefetch_wasted") == 1
    finally:
        _stop(backend, pager)


def test_queue_respects_ttl_cap_and_priority(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH", "idle")
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_TTL", "2")
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_MAX", "2")
    assert enqueue_idle(0, [10], "history", 1.0) == 1
    assert enqueue_idle(0, [11], "history", 4.0) == 1
    assert enqueue_idle(0, [11], "history", 0.5) == 0
    assert enqueue_idle(0, [12], "history", 3.0) == 1
    assert _count("prefetch_dropped") >= 1
    assert drain_idle(3) == [(0, 11), (0, 12)]
    assert _count("prefetch_issued") == 2

    reset_idle()
    for name in _PREFETCH_COUNTERS:
        setattr(COUNTERS, name, 0)
    assert enqueue_idle(0, [9], "history", 1.0) == 1
    assert note_step() == 1
    assert has_idle() is True
    assert note_step() == 2
    assert has_idle() is False
    assert drain_idle(1) == []
    assert _count("prefetch_dropped") >= 1


def test_hit_and_waste_on_a_constructed_trace(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH", "idle")
    note_installed(1, 7)
    assert note_demand(1, 7) is True
    assert note_demand(1, 7) is False
    note_installed(1, 8)
    assert note_evicted(1, 8) is True
    assert note_demand(1, 8) is False
    assert note_wasted(1, 9) is True
    assert _count("prefetch_hits") == 1
    assert _count("prefetch_wasted") == 2


def test_history_skips_residents_and_prefers_the_newest_token():
    history = HistoryAhead(2, window=4)
    history.observe(1, [10, 11, 12])
    history.observe(1, [12, 13, 14])
    found = history.predict(0, resident={12}, k=1, limit=6)
    assert [expert for expert, _priority in found] == [13, 14, 10, 11]
    assert found[0][1] == 1.0
    assert found[2][1] == 0.5
    assert history.predict_layer(0, resident=set(), limit=6) == []


def test_pager_history_enqueues_nonresidents_and_does_not_copy_at_budget_zero(monkeypatch):
    _idle(monkeypatch, budget="0")
    backend, pager = make()
    try:
        _freeze(pager)
        misses = [32, 33, 34, 35, 36, 37]
        pager.begin_token()
        first = pager.end_token([misses], picks())
        assert first["background_enqueued"] == 0
        pager.begin_token()
        second = pager.end_token([misses], picks())
        assert second["background_enqueued"] == 0
        sleep(0.2)
        assert _count("prefetch_issued") == 0
        assert _count("prefetch_enqueued") == 6
        assert _staged(pager) == set()
        with pref._LOCK:
            queued = [(item[4], item[5]) for item in pref._items]
        assert {expert for expert, _source in queued} == set(misses)
        assert {source for _expert, source in queued} == {"history"}
    finally:
        _stop(backend, pager)


def test_idle_mode_turns_stats_on(monkeypatch):
    assert stats_enabled() is False
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH", "idle")
    assert stats_enabled() is True
    body = COUNTERS.as_dict()
    for name in _PREFETCH_COUNTERS:
        assert name in body
