"""Self-tuning victim half-life. The flag is off unless a test sets it."""

from __future__ import annotations

import json
from threading import Event
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.session import DS41Session
from models.demos.blackhole.deepseek_v41.tt.fid_evict_adaptive import (
    DEFAULT_HALF_LIVES,
    AdaptiveEvict,
    parse_half_lives,
    parse_window,
    replay_one_owner,
)
from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import HEAT_DECAY, ZeroStallPager

# Live misses may sit this far above the best fixed half-life. The shadow
# ranks half-lives on demand misses, so a tie on the gated cache can still move.
MISS_MARGIN = 1.01


class Backend:
    def __init__(self):
        self.slot_ids = [[owner * 96 + i for i in range(32)] for owner in range(4)]
        self._poisoned = False
        self.publications = []
        self.write_started, self.allow_write = Event(), Event()
        self.allow_write.set()
        self.fail = False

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
        if not submit:
            self._zero_ordered_pending = list(assignments)
            self.write_started.set()
            return
        before = self.residency
        self.write_started.set()
        assert self.allow_write.wait(5)
        if self.fail:
            self._poisoned = True
            raise RuntimeError("write failed")
        for owner, slot, expert, pages in assignments:
            assert slot == self._zero_inactive_slots[owner] and self.slot_ids[owner][slot] is None
            assert pages == {"expert": expert}
            self._zero_staged[owner] = (slot, expert)
        assert self.residency == before

    def submit_ordered_inactive(self, *, cq_id):
        assignments = self._zero_ordered_pending
        self._zero_ordered_pending = None
        self.stage_inactive(assignments, cq_id=cq_id)

    def commit_inactive(self, replacements):
        assert not self._zero_token_running
        for owner, landing, expert, victim in replacements:
            assert self._zero_staged.pop(owner) == (landing, expert)
            self.slot_ids[owner][landing] = expert
            self.slot_ids[owner][victim] = None
            self._zero_inactive_slots[owner] = victim
        self.publications.append(self.residency)


def _pager():
    backend = Backend()
    pager = ZeroStallPager([backend], [lambda expert: {"expert": expert}], cq_id=1)
    return backend, pager


def _rows():
    row = [[1, 2, 3, 4, 5, 6]]
    return [row], [row]


def _clear_fid(monkeypatch):
    for name in (
        "QWEN38_DS41_FID_EVICT",
        "QWEN38_DS41_FID_EVICT_HLS",
        "QWEN38_DS41_FID_EVICT_WINDOW",
        "QWEN38_DS41_FID_STATS",
        "QWEN38_DS41_FID_GATES",
        "QWEN38_DS41_HEAT_CACHE",
        "QWEN38_DS41_HEAT_PLAIN",
        "QWEN38_DS41_HEAT_TABLE",
        "QWEN38_DS41_PAGER_GAP",
    ):
        monkeypatch.delenv(name, raising=False)


def _one(half_lives=DEFAULT_HALF_LIVES, window=256.0, cap=2, seed=None, heats=None, clock=0):
    seed = [10, 11] if seed is None else list(seed)
    if heats is None:
        heats = {expert: ((index + 1) / 8.0, clock) for index, expert in enumerate(seed)}
    return AdaptiveEvict(
        n_layers=1,
        n_owners=1,
        half_lives=half_lives,
        window=window,
        caps=[[cap]],
        seed_residents=[[seed]],
        seed_heats=[heats],
        clock=clock,
    )


def test_shadow_admits_the_colder_expert_and_counts_one_window():
    step = 0.5 ** (1.0 / 8.0)
    window = 0.5 ** (1.0 / 256.0)
    adapt = _one(half_lives=(8,), heats={10: (5.0, 0), 11: (1.0, 0)})
    adapt.observe(0, 12, 1)
    assert adapt.shadow_members(0, 8, 0) == {10, 12}
    assert adapt.misses[0] == [1.0]
    # A second pick of a resident at the same clock is a hit, not another miss.
    adapt.observe(0, 12, 1)
    assert adapt.shadow_members(0, 8, 0) == {10, 12}
    assert adapt.misses[0] == [1.0]
    adapt.observe(0, 13, 2)
    assert adapt.shadow_members(0, 8, 0) == {10, 13}
    assert adapt.misses[0][0] == 1.0 * window + 1.0
    # The same-clock hit raised 12 from 1 to 2 before the step to clock 2.
    # 10 decays across both steps and stays warmer, so 12 is the one that left.
    assert adapt.heat(0, 0, 10, 2) == (5.0 * step) * step
    assert adapt.heat(0, 0, 12, 2) == 2.0 * step

    tied = _one(half_lives=(8,), heats={10: (3.0, 0), 11: (3.0, 0)})
    tied.observe(0, 12, 1)
    assert tied.shadow_members(0, 8, 0) == {11, 12}


def test_choice_keeps_a_two_percent_margin_and_breaks_ties_toward_longer():
    adapt = _one()
    assert adapt.chosen_half_life(0) == 200
    # 99 is not below 98, so the current half-life stays.
    adapt.misses[0] = [1000.0, 1000.0, 1000.0, 1000.0, 99.0, 100.0]
    assert adapt.choose(0, 0) == 200
    assert adapt.switches[0] == 0
    adapt.misses[0][4] = 90.0
    assert adapt.choose(0, 0) == 64
    assert adapt.switches[0] == 1

    adapt.choice[0] = 0
    adapt.switches[0] = 0
    adapt.misses[0] = [100.0, 90.0, 90.0, 1000.0, 1000.0, 1000.0]
    assert adapt.choose(0, 0) == 16
    assert adapt.switches[0] == 1

    quiet = _one()
    assert quiet.choose(0, 0) == 200
    assert quiet.switches[0] == 0


def test_batched_picks_match_one_expert_at_a_time():
    rows = ([1, 2, 7, 8], [1, 9, 10, 2], [3, 4, 11, 12])

    def run(batched):
        adapt = _one(cap=4, seed=list(range(4)))
        clock = 0
        for row in rows:
            clock += 1
            if batched:
                adapt.observe_many(0, row, clock)
            else:
                for expert in row:
                    adapt.observe(0, expert, clock)
            adapt.choose(0, clock)
        heats = [adapt.heat(0, cand, expert, clock) for cand in range(adapt.n_h) for expert in range(16)]
        members = [sorted(adapt.shadow_members(0, half, 0)) for half in adapt.half_lives]
        return adapt.misses[0], adapt.choice[0], members, heats

    assert run(False) == run(True)


def test_flag_off_pager_keeps_served_heat(monkeypatch, capsys):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT_HLS", "nope")
    backend, pager = _pager()
    try:
        assert pager._fid_adaptive is False
        true_rows, selected_rows = _rows()
        pager.begin_token()
        stats = pager.end_token_rows(true_rows, selected_rows)
        assert stats["background_enqueued"] == 0
        assert pager._heats[0][1] == (1.25, 0)
        assert pager._heat(0, 1) == 1.25 * HEAT_DECAY
        assert pager._ages[0][1] == 1
        pager.begin_token()
        stats = pager.end_token_rows(true_rows, selected_rows)
        assert stats["background_enqueued"] == 0
        assert pager._heats[0][1] == (1.25 * HEAT_DECAY + 1.0, 1)
        assert pager._heat(0, 1) == (1.25 * HEAT_DECAY + 1.0) * HEAT_DECAY
        assert pager._heats[0][2] == (1.375 * HEAT_DECAY + 1.0, 1)
        assert pager._heats[0][8] == (9.0 / 8.0, 0)
        assert pager._heat(0, 8) == (9.0 / 8.0) * HEAT_DECAY ** 2
        assert pager._ages[0][6] == 2
        assert backend.slot_ids[0][0] is None
        assert backend.slot_ids[0][1:7] == [1, 2, 3, 4, 5, 6]
        assert pager._clock == 2
    finally:
        pager.close()
    assert "fid_evict_adaptive" not in capsys.readouterr().out


def test_adaptive_all_hit_uses_the_served_heat(monkeypatch, capsys):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "off")
    off_backend, off = _pager()
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "adaptive")
    backend, pager = _pager()
    try:
        true_rows, selected_rows = _rows()
        for target in (off, pager):
            target.begin_token()
            target.end_token_rows(true_rows, selected_rows)
            target.begin_token()
            stats = target.end_token_rows(true_rows, selected_rows)
            assert stats["background_enqueued"] == 0
        assert pager._heats == off._heats
        assert pager._ages == off._ages
        assert backend.slot_ids == off_backend.slot_ids
        assert pager._fid_adapt.chosen_half_life(0) == 200
        assert pager._fid_adapt.switches[0] == 0
        for owner in backend.slot_ids:
            for expert in owner:
                if expert is None:
                    continue
                assert pager._value(0, expert) == pager._heat(0, expert)
        pager.log_fid_evict()
    finally:
        pager.close()
        off.close()
    text = capsys.readouterr().out
    assert text.count('{"event": "active_set"') == 2
    line = next(line for line in text.splitlines() if "fid_evict_adaptive" in line)
    payload = json.loads(line)
    assert payload["event"] == "fid_evict_adaptive"
    assert payload["half_lives"] == [200]
    assert payload["switches"] == [0]
    assert payload["hist"] == {"200": 1}


def test_other_evict_modes_do_not_build_the_tuner(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT_HLS", "a")
    _, pager = _pager()
    try:
        assert pager._fid_adaptive is False
    finally:
        pager.close()


def test_bad_half_life_and_window_raise_before_the_worker_starts(monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "adaptive")
    for raw in ("a", "0", "-1", "4,4", ","):
        monkeypatch.setenv("QWEN38_DS41_FID_EVICT_HLS", raw)
        with pytest.raises(ValueError):
            _pager()
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT_HLS", "")
    for raw in ("0", "-1", "abc"):
        monkeypatch.setenv("QWEN38_DS41_FID_EVICT_WINDOW", raw)
        with pytest.raises(ValueError):
            _pager()
    monkeypatch.delenv("QWEN38_DS41_FID_EVICT_WINDOW", raising=False)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT_HLS", "8,4")
    _, pager = _pager()
    try:
        assert parse_half_lives("8,4") == (8, 4)
        assert pager._fid_adapt.chosen_half_life(0) == 8
        assert pager._fid_adapt.window == parse_window("")
    finally:
        pager.close()


def _groups(n, cap=4, block=6, ng=8):
    rows = []
    for token in range(n):
        base = ((token // block) % ng) * cap
        rows.append([base + (index % cap) for index in range(6)])
    return rows


def _freq(n, hot=4, gap=5):
    rows = []
    for token in range(n):
        if token % gap == 0:
            rows.append(list(range(hot)) + [40 + (token % 30), 41 + (token % 30)])
        else:
            cold = 40 + (token % 30)
            rows.append([cold, cold, cold, cold, 50 + (token % 20), 70 + (token % 15)])
    return rows


def _best_fixed(rows):
    totals = {
        half: replay_one_owner(rows, cap=4, seed=list(range(4)), fixed=half)["total"] for half in DEFAULT_HALF_LIVES
    }
    winner = min(totals, key=lambda half: (totals[half], -half))
    return winner, totals


def test_synthetic_shift_follows_the_half_life_of_each_regime():
    short = _groups(400)
    long = _freq(800)
    short_run = replay_one_owner(short, cap=4, seed=list(range(4)))
    long_run = replay_one_owner(long, cap=4, seed=list(range(4)))
    assert short_run["chosen"][-100:] == [4] * 100
    assert long_run["chosen"][-100:] == [200] * 100
    short_best, _short_totals = _best_fixed(short)
    long_best, _long_totals = _best_fixed(long)
    # On the short stream, half-lives 4 and 200 tie on live misses. The longer
    # one wins that tie. The shadow still moves to 4, and 4 stays inside the margin.
    assert short_best == 200
    assert short_run["total"] <= _short_totals[short_best] * MISS_MARGIN
    assert long_best == 200
    assert long_run["total"] <= _long_totals[200] * MISS_MARGIN

    rows = short + long
    shifted = replay_one_owner(rows, cap=4, seed=list(range(4)))
    assert shifted["chosen"][300:400] == [4] * 100
    assert shifted["chosen"][-100:] == [200] * 100
    _winner, totals = _best_fixed(rows)
    assert shifted["total"] <= min(totals.values()) * MISS_MARGIN


def test_request_log_is_one_line_and_does_not_mask_failures(capsys):
    adapt = _one()
    adapt.log_line()
    line = capsys.readouterr().out.strip()
    assert json.loads(line) == {"event": "fid_evict_adaptive", "half_lives": [200], "switches": [0], "hist": {"200": 1}}

    engine = StubEngine([], capacity=32)
    engine.pager = SimpleNamespace(
        log_fid_evict=lambda: print('{"event":"fid_evict_adaptive","hist":{"200":1}}', flush=True)
    )
    session = DS41Session(SimpleNamespace(think_end_id=99), engine)
    with pytest.raises(RuntimeError, match="exhausted"):
        session.complete([1], 1)
    assert session.poisoned and engine.poisoned
    assert capsys.readouterr().out.count("fid_evict_adaptive") == 1

    quiet = DS41Session(SimpleNamespace(think_end_id=99), StubEngine([11], capacity=32))
    quiet.complete([1], 1)
    assert "fid_evict_adaptive" not in capsys.readouterr().out
