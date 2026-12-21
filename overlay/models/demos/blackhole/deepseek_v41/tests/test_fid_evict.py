"""Gate-weighted heat. With the flag off each pick adds one."""

import os

import pytest

from models.demos.blackhole.deepseek_v41.tests.test_zero_stall_pager import Backend, make
from models.demos.blackhole.deepseek_v41.tt.fidelity import RANK_WEIGHTS
from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import HEAT_DECAY, ZeroStallPager

_RESIDENT = [1, 2, 3, 4, 5, 6]


def _pass(*rows):
    """One layer. Arguments are true rows; every row is selected as the seeded residents.

    ``end_token_rows`` wants ``[layer][row][six picks]``.
    """
    true = [list(row) for row in rows]
    selected = [list(_RESIDENT) for _ in rows]
    return [true], [selected]


# Touches a seeded resident (1), repeats 32 inside a row, and crosses tokens.
_CALLS = [
    _pass([32, 33, 128, 224, 320, 1]),
    _pass([32, 32, 128, 224, 320, 1], [32, 33, 128, 224, 40, 1]),
    _pass([40, 41, 42, 43, 44, 1]),
]


def _clear(monkeypatch):
    for key in list(os.environ):
        if key.startswith("QWEN38_DS41_FID_") or key in (
            "QWEN38_DS41_HEAT_CACHE",
            "QWEN38_DS41_HEAT_PLAIN",
            "QWEN38_DS41_HEAT_TABLE",
            "QWEN38_DS41_QKPV_NATIVE_N4",
        ):
            monkeypatch.delenv(key, raising=False)


def _close(pager):
    if pager is None or getattr(pager, "_worker", None) is None:
        return
    try:
        if pager._running:
            pager.abandon_token()
    except Exception:
        pass
    try:
        pager.close()
    except Exception:
        pager._worker.join(2)


def _stored(pager):
    with pager._condition:
        return {expert: (entry[0], entry[1]) for expert, entry in pager._heats[0].items()}


def _run(pager, calls, weights=False, prompt=False):
    """Play ``calls`` and return the stored layer-0 heats."""
    for true_rows, selected_rows in calls:
        passed = None
        if weights:
            passed = [[[0.90, 0.20, 0.15, 0.10, 0.10, 0.05] for _ in rows] for rows in true_rows]
        pager.begin_token()
        pager.end_token_rows(true_rows, selected_rows, prompt=prompt, weights=passed)
    return _stored(pager)


def _unit_replay(initial, calls):
    """Default heat: each true pick adds 1.0 at the pass clock. The clock then advances by the row count."""
    heats = {expert: (value, at) for expert, (value, at) in initial.items()}
    clock = 0
    for true_rows, selected_rows in calls:
        for rows in true_rows:
            for row in rows:
                for expert in row:
                    value, at = heats.get(expert, (0.0, clock))
                    heats[expert] = (value * HEAT_DECAY ** (clock - at) + 1.0, clock)
        clock += max((len(rows) for rows in selected_rows), default=0)
    return heats


def _gate_amount(weight):
    """Spec clamp: 6 * weight in [0.05, 6], and NaN stands in as one pick."""
    scaled = 6.0 * weight
    if scaled != scaled:
        return 1.0
    return min(6.0, max(0.05, scaled))


def test_flag_off_matches_unit_pick_heat(monkeypatch, capsys):
    _clear(monkeypatch)
    backend, pager = make()
    initial = _stored(pager)
    try:
        plain = _run(pager, _CALLS)
    finally:
        _close(pager)
    assert plain == _unit_replay(initial, _CALLS)
    assert "fid_evict" not in capsys.readouterr().out

    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "off")
    _, explicit = make()
    try:
        weighted = _run(explicit, _CALLS, weights=True)
    finally:
        _close(explicit)
    assert weighted == plain
    assert "fid_evict" not in capsys.readouterr().out
    assert explicit._fid_evict == "off"


def test_gate_rank0_heats_faster_than_rank5_on_the_same_token(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    _, pager = make()
    try:
        # 32 is rank 0, 37 is rank 5. Neither is resident, so the stored heat is one increment.
        heats = _run(pager, [_pass([32, 33, 34, 35, 36, 37])])
        rank0 = 6.0 * RANK_WEIGHTS[0]
        rank5 = 6.0 * RANK_WEIGHTS[5]
        assert 0.05 < rank5 < rank0 < 6.0
        assert heats[32] == (rank0, 0)
        assert heats[37] == (rank5, 0)
        assert heats[32][0] > heats[37][0]
        # No gate read: the same amounts come from the rank table.
        pager._fid_touch(0, 50, None, rank=0)
        pager._fid_touch(0, 51, None, rank=5)
        assert pager._heats[0][50][0] == rank0
        assert pager._heats[0][51][0] == rank5
    finally:
        _close(pager)


def test_replacements_evicts_the_low_gate_expert_when_pick_counts_match(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    backend, pager = make()
    try:
        high, low = 10, 20
        row = [high, 2, 3, 4, 5, low]
        assert row.count(high) == row.count(low) == 1
        # Low gate sits at the higher slot. Equal heat would evict the high-gate expert.
        assert backend.slot_ids[0].index(low) > backend.slot_ids[0].index(high)
        clock = pager._clock
        for expert in pager._heats[0]:
            pager._heats[0][expert] = (50.0, clock)
        pager._heats[0][high] = (0.0, clock)
        pager._heats[0][low] = (0.0, clock)
        _run(pager, [_pass(row)])
        pager._ages[0][high] = pager._ages[0][low] = 4
        assert pager._heats[0][high][0] == 6.0 * RANK_WEIGHTS[0]
        assert pager._heats[0][low][0] == 6.0 * RANK_WEIGHTS[5]
        assert pager._heats[0][low][0] < pager._heats[0][high][0]
        landing = backend._zero_inactive_slots[0]
        (owner, _landing, _expert, victim) = pager._replacements(0, [(0, landing, 32)])[0]
        assert owner == 0
        assert backend.slot_ids[0][victim] == low
    finally:
        _close(pager)


def _decayed(value, stored_at, at):
    return value * HEAT_DECAY ** (at - stored_at)


def test_rank5_resident_loses_its_slot_to_a_rank0_miss_repeated_on_two_tokens(monkeypatch):
    """Expert 1 is heated only by rank-5 picks. Expert 32 is rank 0 on the next two tokens.

    Two rank-5 picks land in one pass, so both add at the same clock. The rank-0 miss is
    not on that pass. After one miss token its heat is still inside the 0.5 margin of the
    decayed resident. After the second it clears the margin, and publication gives 32
    the resident's slot. Admission reads heat when the miss is touched, before the clock
    steps at the end of the pass.
    """
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    backend, pager = make()
    try:
        resident, miss = 1, 32
        rank5 = 6.0 * RANK_WEIGHTS[5]
        rank0 = 6.0 * RANK_WEIGHTS[0]
        assert 0.05 < rank5 < rank0 < 6.0
        clock = pager._clock
        for expert in pager._heats[0]:
            pager._heats[0][expert] = (50.0, clock)
        pager._heats[0][resident] = (0.0, clock)

        # Rank 5 only. Two rows, one pass: both touches share clock 0, then the clock advances by 2.
        preheat = [2, 3, 4, 5, 6, resident]
        assert preheat[5] == resident and miss not in preheat
        _run(pager, [_pass(preheat, preheat)])
        resident_heat = 2.0 * rank5
        assert pager._heats[0][resident] == (resident_heat, 0)
        assert pager._clock == 2
        assert list(pager._queue) == []

        # Rank 0 is the miss. The resident is not picked again, so its heat only decays.
        miss_row = [miss, 2, 3, 4, 5, 6]
        assert miss_row[0] == miss and resident not in miss_row
        residents = [expert for expert in pager._maps[0][0] if expert is not None]
        seen = {
            expert: _decayed(pager._heats[0][expert][0], pager._heats[0][expert][1], pager._clock)
            for expert in residents
        }
        assert min(seen, key=seen.get) == resident
        assert not rank0 > seen[resident] + 0.5

        pager.begin_token()
        first = pager.end_token_rows(*_pass(miss_row))
        assert pager._heats[0][resident] == (resident_heat, 0)
        assert pager._heats[0][miss] == (rank0, 2)
        assert first["background_enqueued"] == 0
        assert list(pager._queue) == []
        assert pager._clock == 3

        miss_after_two = rank0 * HEAT_DECAY + rank0
        resident_at_second = _decayed(resident_heat, 0, 3)
        assert miss_after_two > resident_at_second + 0.5
        pager.begin_token()
        second = pager.end_token_rows(*_pass(miss_row))
        assert pager._heats[0][resident] == (resident_heat, 0)
        assert pager._heats[0][miss] == (miss_after_two, 3)
        assert second["background_enqueued"] == 1

        landing = backend._zero_inactive_slots[0]
        victim = pager._replacements(0, [(0, landing, miss)])[0][3]
        assert backend.slot_ids[0][victim] == resident
        pager.quiesce()
        published = pager.begin_token()
        assert published["published"] == 1
        assert backend.slot_ids[0][landing] == miss
        assert resident not in backend.slot_ids[0]
        assert miss in backend.slot_ids[0]
    finally:
        _close(pager)


def test_gate_amount_clamps_and_nan_is_one_pick(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    _, pager = make()
    try:
        cases = [
            (70, 0.0, 0.05),
            (71, -1.0, 0.05),
            (72, 0.05 / 6.0, 0.05),
            (73, 1.0, 6.0),
            (74, 2.0, 6.0),
            (75, float("nan"), 1.0),
            (76, float("inf"), 6.0),
            (77, float("-inf"), 0.05),
        ]
        for expert, weight, expected in cases:
            assert _gate_amount(weight) == expected
            pager._fid_touch(0, expert, weight, rank=0)
            assert pager._heats[0][expert][0] == expected
        # Two clamped touches add; the floor is not a one-shot flag.
        pager._fid_touch(0, 78, 0.0, rank=0)
        pager._fid_touch(0, 78, 0.0, rank=0)
        assert pager._heats[0][78][0] == 0.1
        # A row whose normalized weights fall outside [0.05/6, 1] clamps through token end.
        # 2/1.5 * 6 = 8 -> 6. -0.5/1.5 * 6 = -2 -> 0.05. A NaN row adds 1 per pick.
        wide = [2.0, -0.5, 0.0, 0.0, 0.0, 0.0]
        missing = [float("nan"), 0.2, 0.2, 0.2, 0.2, 0.2]
        assert sum(wide) == pytest.approx(1.5)
        fresh = [80, 81, 82, 83, 84, 85]
        nan_row = [90, 91, 92, 93, 94, 95]
        pager.begin_token()
        pager.end_token_rows(*_pass(fresh, nan_row), weights=[[wide, missing]])
        assert pager._heats[0][80][0] == 6.0
        assert pager._heats[0][81][0] == 0.05
        assert pager._heats[0][82][0] == 0.05
        assert all(pager._heats[0][expert][0] == 1.0 for expert in nan_row)
        # A present weight does not need a rank. 0.5 stays inside the clamp, so the heat is 3.
        pager._fid_touch(0, 79, 0.5)
        assert pager._heats[0][79][0] == 3.0
    finally:
        _close(pager)


def test_off_call_without_rank_still_adds_one(monkeypatch):
    _clear(monkeypatch)
    _, pager = make()
    try:
        pager._fid_touch(0, 60, None)
        pager._fid_touch(0, 61, 0.9)
        assert pager._heats[0][60][0] == 1.0
        assert pager._heats[0][61][0] == 1.0
    finally:
        _close(pager)


def test_prompt_picks_stay_one_heat_when_gate_is_on(monkeypatch):
    _clear(monkeypatch)
    calls = [_pass([32, 33, 128, 224, 320, 1])]
    _, off = make()
    try:
        off_heats = _run(off, calls, prompt=True, weights=True)
    finally:
        _close(off)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    _, gated = make()
    try:
        gate_heats = _run(gated, calls, prompt=True, weights=True)
    finally:
        _close(gated)
    assert gate_heats == off_heats
    assert gate_heats[32] == (1.0, 0)
    assert gate_heats[32][0] != 6.0 * RANK_WEIGHTS[0]


def test_heat_cache_and_plain_match_the_default_gate_path(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    calls = [
        _pass([32, 33, 34, 1, 36, 37]),
        _pass([32, 33, 34, 1, 36, 37]),
    ]
    _, default = make()
    try:
        baseline = _run(default, calls)
    finally:
        _close(default)
    rank0 = 6.0 * RANK_WEIGHTS[0]
    assert baseline[32] == (rank0 * HEAT_DECAY + rank0, 1)
    assert baseline[32][0] != 1.0 + 1.0

    monkeypatch.setenv("QWEN38_DS41_HEAT_CACHE", "1")
    _, cached = make()
    try:
        cache_heats = _run(cached, calls)
    finally:
        _close(cached)
    monkeypatch.delenv("QWEN38_DS41_HEAT_CACHE")
    monkeypatch.setenv("QWEN38_DS41_HEAT_PLAIN", "1")
    _, plain = make()
    try:
        plain_heats = _run(plain, calls)
    finally:
        _close(plain)
    assert cache_heats == baseline
    assert plain_heats == baseline


def test_gate_logs_once(monkeypatch, capsys):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "gate")
    monkeypatch.setattr(
        "models.demos.blackhole.deepseek_v41.tt.zero_stall_pager._FID_EVICT_LOGGED",
        False,
    )
    first = second = None
    try:
        _, first = make()
        _, second = make()
        assert first._fid_evict == second._fid_evict == "gate"
    finally:
        _close(first)
        _close(second)
    assert capsys.readouterr().out.count('{"event": "fid_evict", "mode": "gate"}') == 1


def test_unknown_evict_mode_names_the_value(monkeypatch):
    _clear(monkeypatch)
    for value in ("evict1", "on"):
        monkeypatch.setenv("QWEN38_DS41_FID_EVICT", value)
        with pytest.raises(ValueError, match=value):
            ZeroStallPager([Backend()], [lambda expert: {"expert": expert}], cq_id=1)
