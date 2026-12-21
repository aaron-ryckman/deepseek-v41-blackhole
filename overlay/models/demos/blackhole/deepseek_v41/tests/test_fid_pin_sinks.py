"""Pin attention-sink experts. Default off: no loader calls, no new fields, same victims."""

import os

import pytest

from models.demos.blackhole.deepseek_v41.tests.test_zero_stall_pager import Backend
from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    COUNTERS,
    SINK_EXPERTS,
    parse_pin_list,
    pins_enabled,
    replaceable_after_pin,
    resolved_pins,
    sink_pin_owners,
    stats_enabled,
)
from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager
from models.demos.blackhole.deepseek_v41.tt.zero_stall_trace import resident_rows

_PIN_NAMES = ("pin_full", "pin_slice", "pin_prompt_full", "pin_prompt_slice")


def _clear(monkeypatch):
    for key in list(os.environ):
        if key.startswith("QWEN38_DS41_FID_") or key in (
            "QWEN38_DS41_HEAT_CACHE",
            "QWEN38_DS41_HEAT_PLAIN",
            "QWEN38_DS41_HEAT_TABLE",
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


def _open(loader=None):
    backend = Backend()
    if loader is None:
        loader = lambda expert: {"expert": expert}
    pager = ZeroStallPager([backend], [loader], cq_id=1)
    # Boundary publication does not need the bias controller. The helper loads
    # pins the way a test used to rely on the constructor to load them.
    pager.install_fid_pins()
    return backend, pager


def _counting():
    calls = []

    def loader(expert):
        calls.append(expert)
        return {"expert": expert}

    return calls, loader


def _fail(_expert):
    raise AssertionError("initialization loaded weights")


def _victim(pager, backend, owner=0):
    landing = backend._zero_inactive_slots[owner]
    _owner, _landing, _expert, slot = pager._replacements(0, [(owner, landing, 50)])[0]
    return backend.slot_ids[owner][slot]


def _lowest_value(pager, backend, owner=0):
    """Victim _value would pick, ignoring pin sets."""
    landing = backend._zero_inactive_slots[owner]
    slots = [
        slot
        for slot in range(len(backend.slot_ids[owner]))
        if slot != landing and backend.slot_ids[owner][slot] is not None
    ]

    def rank(slot):
        resident = backend.slot_ids[owner][slot]
        return (pager._value(0, resident), pager._ages[0].get(resident, 0), slot)

    return backend.slot_ids[owner][min(slots, key=rank)]


def _fingerprint(pager, backend):
    pager.quiesce()
    with pager._condition:
        heats = tuple(sorted((expert, entry[0], entry[1]) for expert, entry in pager._heats[0].items()))
        queued = tuple(pager._queue)
    return (
        list(backend._zero_inactive_slots),
        backend.residency,
        heats,
        queued,
        pager.loads_completed,
        pager._published_total,
        set(pager._fid_pins),
    )


def test_parse_pin_list_and_sink_union(monkeypatch):
    _clear(monkeypatch)
    assert pins_enabled() is False
    assert resolved_pins() == ()
    assert parse_pin_list(" 20:180 , 21:320 ,") == ((20, 180), (21, 320))
    assert parse_pin_list(",") == ()
    assert parse_pin_list("  ") == ()
    assert parse_pin_list("0:0") == ((0, 0),)
    assert parse_pin_list("39:383") == ((39, 383),)

    for bad in ("20-180", "x:1", "1:", ":2", "-1:2", "1:-2", "40:1", "1:384", "1:1.5"):
        with pytest.raises(ValueError):
            parse_pin_list(bad)

    monkeypatch.setenv("QWEN38_DS41_FID_PIN_SINKS", "0")
    monkeypatch.setenv("QWEN38_DS41_FID_PIN", "")
    assert pins_enabled() is False and resolved_pins() == ()
    monkeypatch.setenv("QWEN38_DS41_FID_PIN", ",")
    assert pins_enabled() is False and resolved_pins() == ()

    monkeypatch.setenv("QWEN38_DS41_FID_PIN_SINKS", "1")
    monkeypatch.setenv("QWEN38_DS41_FID_PIN", "20:180, 1:2 ,")
    assert pins_enabled() is True
    pins = resolved_pins()
    assert pins[: len(SINK_EXPERTS)] == SINK_EXPERTS
    assert pins.count((20, 180)) == 1
    assert pins[-1] == (1, 2)
    assert stats_enabled() is True


def test_sink_list_matches_the_atlas_and_costs_one_seat():
    assert len(SINK_EXPERTS) == 16
    assert len({layer for layer, _expert in SINK_EXPERTS}) == 15
    assert all(20 <= layer <= 35 and layer != 32 for layer, _expert in SINK_EXPERTS)
    owners = sink_pin_owners()
    assert owners == {
        (28, 0): [7],
        (30, 0): [50],
        (20, 1): [180],
        (22, 1): [121],
        (26, 1): [170],
        (23, 2): [268],
        (25, 2): [244],
        (27, 2): [223],
        (29, 2): [243],
        (21, 3): [320],
        (24, 3): [339],
        (31, 3): [370],
        (33, 3): [332],
        (34, 3): [344],
        (35, 3): [316, 364],
    }
    assert 32 not in {layer for layer, _owner in owners}
    assert replaceable_after_pin(13, 1) == 11
    assert replaceable_after_pin(13, 2) == 10
    assert replaceable_after_pin(13, 0) == 12
    with pytest.raises(ValueError):
        replaceable_after_pin(13, 13)


def test_pin_fields_stay_out_of_the_snapshot_when_unset(monkeypatch):
    _clear(monkeypatch)
    assert stats_enabled() is False
    hidden = COUNTERS.as_dict()
    for name in _PIN_NAMES:
        assert name not in hidden
    monkeypatch.setenv("QWEN38_DS41_FID_PIN_SINKS", "1")
    assert stats_enabled() is True
    shown = COUNTERS.as_dict()
    for name in _PIN_NAMES:
        assert name in shown
        assert type(shown[name]) is int


def test_flags_off_matches_explicit_off_and_evicts_the_cold_expert(monkeypatch, capsys):
    _clear(monkeypatch)
    before = {name: getattr(COUNTERS, name) for name in _PIN_NAMES}
    calls_unset, loader_unset = _counting()
    unset_backend, unset = _open(loader_unset)
    try:
        assert calls_unset == []
        assert unset._fid_pins == set()
        capsys.readouterr()
        unset.begin_token()
        unset.end_token_rows([[[32, 33, 128, 224, 320, 321]]], [[[1, 2, 3, 4, 5, 6]]])
        unset_out = capsys.readouterr().out
        unset_fp = _fingerprint(unset, unset_backend)
    finally:
        _close(unset)

    monkeypatch.setenv("QWEN38_DS41_FID_PIN_SINKS", "0")
    monkeypatch.setenv("QWEN38_DS41_FID_PIN", "")
    calls_off, loader_off = _counting()
    off_backend, off = _open(loader_off)
    try:
        assert calls_off == []
        assert off._fid_pins == set()
        off.begin_token()
        off.end_token_rows([[[32, 33, 128, 224, 320, 321]]], [[[1, 2, 3, 4, 5, 6]]])
        off_out = capsys.readouterr().out
        off_fp = _fingerprint(off, off_backend)
        clock = off._clock
        for expert in off._heats[0]:
            off._heats[0][expert] = (50.0, clock)
        off._heats[0][7] = (0.0, clock)
        assert _lowest_value(off, off_backend) == 7
        assert _victim(off, off_backend) == 7
    finally:
        _close(off)

    assert unset_fp == off_fp
    assert calls_unset == calls_off
    assert unset_out == off_out
    assert "fid_pin" not in unset_out
    assert {name: getattr(COUNTERS, name) for name in _PIN_NAMES} == before


def test_startup_loads_a_missing_pin_and_keeps_a_resident_one(monkeypatch):
    _clear(monkeypatch)
    opened = []
    try:
        monkeypatch.setenv("QWEN38_DS41_FID_PIN", "0:50")
        calls, loader = _counting()
        backend, pager = _open(loader)
        opened.append(pager)
        assert calls == [50]
        assert 50 in backend.slot_ids[0]
        assert 50 in pager._active_sets[0]
        assert not pager._pinned
        others = [expert for expert in backend.slot_ids[0] if expert is not None and expert != 50]
        assert others
        assert pager._heat(0, 50) >= max(pager._heat(0, expert) for expert in others)
        assert pager._heat(0, 50) > 0.0

        monkeypatch.setenv("QWEN38_DS41_FID_PIN", "0:0")
        kept_calls, kept_loader = _counting()
        kept_backend, kept = _open(kept_loader)
        opened.append(kept)
        assert kept_calls == []
        assert kept_backend.slot_ids[0][0] == 0
        assert kept_backend._zero_inactive_slots[0] == 1
        assert kept_backend.slot_ids[0][1] is None

        monkeypatch.delenv("QWEN38_DS41_FID_PIN", raising=False)
        monkeypatch.setenv("QWEN38_DS41_FID_PIN_SINKS", "1")
        sink_backend, sinks = _open(_fail)
        opened.append(sinks)
        assert sink_backend._zero_inactive_slots == [0, 0, 0, 0]
        assert sinks._fid_pin_layers[0] == set()
        assert len(sinks._fid_pins) == 16
    finally:
        for pager in opened:
            _close(pager)


def test_redo_cannot_displace_a_pin(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_PIN", "0:0,0:2")
    calls, loader = _counting()
    backend, pager = _open(loader)
    try:
        assert calls == []
        assert backend.slot_ids[0][0] == 0 and backend.slot_ids[0][2] == 2
        loaded, missing = pager.force_resident([(0, 50)], seconds=5)
        assert (loaded, missing) == (1, [])
        assert calls == [50]
        resident = {expert for expert in backend.slot_ids[0] if expert is not None}
        assert {0, 2, 50} <= resident
        assert not pager._pinned
    finally:
        _close(pager)

    monkeypatch.setenv("QWEN38_DS41_FID_PIN", "0:31")
    backend, pager = _open()
    try:
        clock = pager._clock
        for expert in list(pager._heats[0]):
            pager._heats[0][expert] = (50.0, clock)
        pager._heats[0][31] = (0.0, clock)
        assert _lowest_value(pager, backend) == 31
        with pager._condition:
            pager._recompute_pins([(0, 50)])
            assert (0, 31) not in pager._pinned
            with pytest.raises(RuntimeError, match="no unpinned victim"):
                pager._replacements(0, [(0, backend._zero_inactive_slots[0], 50)])
            pager._pinned.clear()
            pager._desired.clear()
            pager._recompute_pins([(0, 50), (0, 51)])
            assert (0, 31) not in pager._pinned
            assert _victim(pager, backend) == 30
            pager._pinned.clear()
            pager._desired.clear()
        loaded, missing = pager.force_resident([(0, 50), (0, 51)], seconds=5)
        assert 31 in backend.slot_ids[0]
        assert 50 in backend.slot_ids[0]
        assert (0, 51) in missing
        assert loaded == 1
        assert not pager._pinned
        clock = pager._clock
        for expert in backend.slot_ids[0]:
            if expert is not None:
                pager._heats[0][expert] = (50.0, clock)
        pager._heats[0][31] = (0.0, clock)
        assert _lowest_value(pager, backend) == 31
        assert _victim(pager, backend) != 31
    finally:
        _close(pager)


def test_pin_counters_split_prompt_and_decode_and_slices_stay_zero_once_resident(monkeypatch):
    """Slice counters stay 0 when the booked row is the published resident map.

    ``install_fid_pins`` returns only after an in-range pin is resident and
    published. The first prompt pass, including the BOS row, books that map.
    ``pin_slice`` and ``pin_prompt_slice`` move only when a caller books a
    selection that dropped the pin. There is no later warm-up token.
    """
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_PIN", "0:1")
    saved = {name: getattr(COUNTERS, name) for name in _PIN_NAMES}
    backend, pager = _open()
    try:
        assert 1 in pager._active_sets[0]
        prompt_true = [[[1, 2, 3, 4, 5, 6]]]
        prompt_selected = [resident_rows(prompt_true[0], pager._maps[0])]
        assert 1 in prompt_selected[0][0]
        pager.begin_token()
        pager.end_token_rows(prompt_true, prompt_selected, prompt=True)
        assert getattr(COUNTERS, "pin_prompt_full") == saved["pin_prompt_full"] + 1
        assert getattr(COUNTERS, "pin_prompt_slice") == saved["pin_prompt_slice"]
        assert getattr(COUNTERS, "pin_slice") == saved["pin_slice"]

        decode_true = [[[1, 1, 2, 3, 4, 5]]]
        decode_selected = [resident_rows([[1, 2, 3, 4, 5, 6]], pager._maps[0])]
        pager.begin_token()
        pager.end_token_rows(decode_true, decode_selected, prompt=False)
        assert getattr(COUNTERS, "pin_full") == saved["pin_full"] + 1
        assert getattr(COUNTERS, "pin_slice") == saved["pin_slice"]

        missed = [[[32, 33, 34, 35, 36, 1]]]
        booked = [resident_rows(missed[0], pager._maps[0])]
        assert 1 in booked[0][0]
        pager.begin_token()
        pager.end_token_rows(missed, booked, prompt=True)
        assert getattr(COUNTERS, "pin_prompt_slice") == saved["pin_prompt_slice"]
        assert getattr(COUNTERS, "pin_slice") == saved["pin_slice"]

        pager.begin_token()
        pager.end_token_rows([[[1, 2, 3, 4, 5, 6]]], [[[2, 3, 4, 5, 6, 7]]], prompt=False)
        assert getattr(COUNTERS, "pin_slice") == saved["pin_slice"] + 1
        shown = COUNTERS.as_dict()
        assert shown["pin_slice"] == saved["pin_slice"] + 1
        pager.quiesce()
        assert 1 in backend.slot_ids[0]
    finally:
        for name, value in saved.items():
            setattr(COUNTERS, name, value)
        _close(pager)
