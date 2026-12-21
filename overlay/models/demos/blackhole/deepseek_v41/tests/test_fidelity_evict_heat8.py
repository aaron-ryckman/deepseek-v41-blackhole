"""Victim score with a half-life of 8 tokens. Default off.

Admission stays on the 200-token heat in every case.
"""

import pytest

from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import (
    ADMISSION_MARGIN,
    HEAT_DECAY,
    ZeroStallPager,
)


class Backend:
    def __init__(self, owners):
        self.slot_ids = [list(owner) for owner in owners]
        self._poisoned = False
        self._zero_staged = {}
        self._zero_token_running = False
        self.staged = []

    @property
    def residency(self):
        return tuple(tuple(owner) for owner in self.slot_ids)

    def configure_inactive_slots(self, slots):
        self._zero_inactive_slots = list(slots)
        self._zero_staged = {}
        self._zero_token_running = False
        for owner, slot in enumerate(slots):
            self.slot_ids[owner][slot] = None

    def stage_inactive(self, assignments, *, cq_id, submit=True, host_sync=True):
        self.staged.append([(owner, slot, expert) for owner, slot, expert, _pages in assignments])
        for owner, slot, expert, _pages in assignments:
            self._zero_staged[owner] = (slot, expert)

    def commit_inactive(self, replacements):
        for owner, landing, expert, victim in replacements:
            assert self._zero_staged.pop(owner) == (landing, expert)
            self.slot_ids[owner][landing] = expert
            self.slot_ids[owner][victim] = None
            self._zero_inactive_slots[owner] = victim


def shutdown(pager):
    if pager is None or pager._closed:
        return
    try:
        if pager._running:
            pager.abandon_token()
    except RuntimeError:
        pass
    pager.close()


def make_small():
    """Six residents and one landing slot, so the constructor's active-count check passes."""
    backend = Backend([[10, 20, 30, 40, 50, 60, None]])
    pager = ZeroStallPager([backend], [lambda expert: None], cq_id=1)
    return backend, pager


def test_heat8_evicts_the_expert_used_longer_ago(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "heat8")
    backend, pager = make_small()
    try:
        clock = pager._clock
        # Same 200-token heat and the same age. Slot 0 would win on a tie.
        # The fast score remembers that 20 was used 32 tokens ago and 10 was used now.
        for slot, expert in enumerate(backend.slot_ids[0]):
            if expert is None:
                continue
            pager._heats[0][expert] = (5.0, clock)
            pager._ages[0][expert] = 3
            pager._fast_heats[0][expert] = (5.0, clock)
        stale, recent = 20, 10
        pager._fast_heats[0][stale] = (5.0, clock - 32)
        before = pager._fast_heat(0, recent)
        pager._touch(0, recent)
        pager._heats[0][recent] = (5.0, clock)
        assert pager._heat(0, recent) == pytest.approx(pager._heat(0, stale))
        assert pager._fast_heat(0, recent) == pytest.approx(before + 1.0)
        assert pager._fast_heat(0, stale) < pager._fast_heat(0, recent)
        landing = backend._zero_inactive_slots[0]
        _owner, _landing, _expert, victim = pager._replacements(0, [(0, landing, 90)])[0]
        assert backend.slot_ids[0][victim] == stale

        # Admission still reads the 200-token heat. A hot fast score does not open the gate.
        pager._fast_heats[0][91] = (100.0, clock)
        pager._heats[0][91] = (0.0, clock)
        assert pager._worth_loading(0, 91) is False
        pager._heats[0][91] = (100.0, clock)
        pager._fast_heats[0][91] = (0.0, clock)
        assert pager._worth_loading(0, 91) is True
        assert pager._heat(0, 91) > min(pager._heat(0, expert) for expert in (10, 20)) + ADMISSION_MARGIN
    finally:
        shutdown(pager)


def test_heat8_plain_entries_and_half_life_dial(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "heat8")
    monkeypatch.setenv("QWEN38_DS41_HEAT_PLAIN", "1")
    backend, pager = make_small()
    try:
        assert isinstance(pager._fast_heats[0][10], list)
        clock = pager._clock
        for expert in (10, 20, 30, 40, 50, 60):
            pager._heats[0][expert] = [5.0, clock]
            pager._ages[0][expert] = 3
            pager._fast_heats[0][expert] = [5.0, clock]
        pager._fast_heats[0][20] = [5.0, clock - 32]
        landing = backend._zero_inactive_slots[0]
        _owner, _landing, _expert, victim = pager._replacements(0, [(0, landing, 90)])[0]
        assert backend.slot_ids[0][victim] == 20
    finally:
        shutdown(pager)

    def read_back(half_life):
        monkeypatch.setenv("QWEN38_DS41_FID_EVICT_HALF_LIFE", str(half_life))
        _backend, dialed = make_small()
        try:
            dialed._fast_heats[0][10] = (8.0, dialed._clock - 8)
            return dialed._fast_heat(0, 10)
        finally:
            shutdown(dialed)

    assert read_back(8) == pytest.approx(4.0)
    assert read_back(1) == pytest.approx(8.0 / 256.0)
    # A non-positive dial is not a half-life. The score stays on the default of 8.
    assert read_back(0) == pytest.approx(4.0)
    assert read_back(-3) == pytest.approx(4.0)


def _play_baseline():
    backend, pager = make_small()
    try:
        pager.hold_writes(True)
        pager.begin_token()
        pager.end_token_rows([[[10, 20, 30, 40, 50, 7]]], [[[10, 20, 30, 40, 50]]])
        with pager._condition:
            after_first = list(pager._queue)
        # Each end closes the token. The second row is its own pass, still with writes held.
        pager.begin_token()
        pager.end_token_rows([[[7, 7, 7, 7, 7, 7]]], [[[]]])
        with pager._condition:
            after_second = list(pager._queue)
            outstanding = set(pager._outstanding)
        pager.hold_writes(False)
        pager.quiesce()
        ready = {layer: list(rows) for layer, rows in pager._ready.items()}
        pager.begin_token()
        stats = pager.stats()
        stats.pop("publication_total_ms")
        resident = {expert for expert in backend.slot_ids[0] if expert is not None}
        return {
            "after_first": after_first,
            "after_second": after_second,
            "outstanding_before_publish": outstanding,
            "ready": ready,
            "outstanding_after": set(pager._outstanding),
            "resident": resident,
            "ages": dict(pager._ages[0]),
            "clock": pager._clock,
            "heat": {expert: pager._heat(0, expert) for expert in (10, 20, 30, 40, 50, 60, 7)},
            "no_fast_score": pager._fast_heats is None,
            "value_is_heat": pager._value(0, 10) == pager._heat(0, 10),
            "stats": stats,
        }
    finally:
        shutdown(pager)


def test_flag_off_matches_baseline_sequence(monkeypatch):
    monkeypatch.delenv("QWEN38_DS41_FID_EVICT", raising=False)
    monkeypatch.delenv("QWEN38_DS41_FID_EVICT_HALF_LIFE", raising=False)
    monkeypatch.delenv("QWEN38_DS41_HEAT_PLAIN", raising=False)
    unset = _play_baseline()
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "off")
    off = _play_baseline()
    # Gate weighting changes heat. Only unset and "off" must match the baseline.
    assert unset == off

    decay = HEAT_DECAY
    assert unset["after_first"] == []
    assert unset["after_second"] == [(0, [(0, 7)])]
    assert unset["outstanding_before_publish"] == {0}
    assert unset["ready"] == {0: [(0, 6, 7)]}
    assert unset["outstanding_after"] == set()
    assert unset["resident"] == {10, 20, 30, 40, 50, 7}
    assert unset["ages"] == {10: 1, 20: 1, 30: 1, 40: 1, 50: 1}
    assert unset["clock"] == 2
    assert unset["no_fast_score"] is True
    assert unset["value_is_heat"] is True
    assert unset["heat"][10] == pytest.approx(1.125 * decay ** 2)
    assert unset["heat"][60] == pytest.approx(0.75 * decay ** 2)
    assert unset["heat"][7] == pytest.approx((decay + 6.0) * decay)
    stats = unset["stats"]
    assert stats["loads_completed"] == 1
    assert stats["published_total"] == 1
    assert stats["background_enqueued_total"] == 1
    assert stats["substitutions_total"] == 2
    assert stats["pending_layers"] == 0
    assert stats["queued_pages"] == 0
