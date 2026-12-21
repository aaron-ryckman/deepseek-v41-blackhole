# SPDX-License-Identifier: Apache-2.0
"""Host checks for native route booking. Off leaves the Python booking in place."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt import route_book
from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    COUNTERS,
    active_flags,
    note_submission_pass,
)
from models.demos.blackhole.deepseek_v41.tt.route_book import RUNTIME, SWITCH, book_resident_routes
from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan
from models.demos.blackhole.deepseek_v41.tt.zero_stall_trace import resident_rows, route_faults

STATS = "QWEN38_DS41_FID_STATS"
ROUTE_NAMES = ("submission_route_book_native", "submission_route_book_native_apply")


@pytest.fixture(autouse=True)
def _reset_log():
    route_book._logged = False
    yield
    route_book._logged = False


def _plan(maps):
    plan = object.__new__(RowPlan)
    plan.card_slices = plan.route_check = True
    plan.prefill = False
    plan.position = 4
    plan.route_totals = dict(passes=0, faults=0)
    plan._stands_logged = True
    plan.views = [SimpleNamespace(residency=mapping) for mapping in maps]
    plan.pager = SimpleNamespace(token_residency=lambda layers: maps[:layers], _token_versions=[1] * len(maps))
    return plan


def _install_ttnn(monkeypatch, native):
    module = ModuleType("ttnn")
    module._ttnn = SimpleNamespace(tensor=SimpleNamespace(experimental_book_resident_routes=native))
    monkeypatch.setitem(sys.modules, "ttnn", module)
    return module


def test_off_books_in_python_and_does_not_call_native(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)

    def native(*_args):
        raise AssertionError("native route book was called")

    _install_ttnn(monkeypatch, native)
    maps = [[[0, 2, None], [4, 6], [8, 9], []], [list(range(384))]]
    true = [
        [[10, 0, 11, 2, 12, 13], [0, 2, 4, 6, 8, 9]],
        [[0, 96, 192, 288, 1, 97]],
    ]
    device = [row[:] for row in true]
    plan = _plan(maps)
    assert plan.book_routes([true, device], 2, False) == len(route_faults(device, maps))
    assert plan.true is true
    assert plan.selected_picks == [resident_rows(layer, mapping) for layer, mapping in zip(true, maps)]
    assert SWITCH not in active_flags()


def test_on_publishes_the_native_lists_on_this_call(monkeypatch, capsys):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    seen = {}

    def native(rows, maps, fault_rows):
        seen["args"] = (rows, maps, fault_rows)
        return [[["7", "8"]]], [(0, 0, 3)]

    _install_ttnn(monkeypatch, native)
    raw = [[["1", "2"]]]
    faults = [[["3"]]]
    plan = _plan([[[1, 2, 7, 8]]])
    plan.route_check = True
    before = COUNTERS.submission_route_book_native_apply
    assert plan.book_routes([raw, faults], 1, False) == 1
    assert seen["args"][0] is raw
    assert seen["args"][2] is faults
    assert plan.true is raw
    assert plan.selected_picks == [[["7", "8"]]]
    assert capsys.readouterr().out.count('{"event": "route_book_native"}') == 1
    assert COUNTERS.submission_route_book_native_apply == before + 1
    plan.route_check = False
    plan.book_routes([raw, faults], 1, False)
    assert '{"event": "route_book_native"}' not in capsys.readouterr().out


def test_missing_symbol_fails_closed(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    module = ModuleType("ttnn")
    module._ttnn = SimpleNamespace(tensor=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "ttnn", module)
    before = COUNTERS.submission_route_book_native_apply
    with pytest.raises(RuntimeError, match=RUNTIME) as raised:
        book_resident_routes([[1]], [[2]], [[[1]]])
    assert SWITCH in str(raised.value)
    assert COUNTERS.submission_route_book_native_apply == before


def test_pass_counter_stays_hidden_until_the_switch_is_on(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setenv(STATS, "1")
    before = {name: getattr(COUNTERS, name) for name in ROUTE_NAMES}
    assert not any(name in ROUTE_NAMES for name in COUNTERS.as_dict())
    note_submission_pass()
    assert {name: getattr(COUNTERS, name) for name in ROUTE_NAMES} == before
    monkeypatch.setenv(SWITCH, "1")
    note_submission_pass()
    shown = [name for name in COUNTERS.as_dict() if name in ROUTE_NAMES]
    assert shown == list(ROUTE_NAMES)
    assert COUNTERS.submission_route_book_native == before["submission_route_book_native"] + 1
    assert COUNTERS.submission_route_book_native_apply == before["submission_route_book_native_apply"]
    assert active_flags()[SWITCH] == "1"


def test_prompt_finish_check_keeps_python_booking(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.prompt_finish import PromptFinish
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_trace import prepare_residency

    monkeypatch.setenv(SWITCH, "1")

    def native(*_args):
        raise AssertionError("checked prompt finish called native booking")

    _install_ttnn(monkeypatch, native)
    maps = [[[0, 1, 2, 3], [4], [], []]]
    state = PromptFinish()
    state.control = {"arm": "A", "enabled": False, "check": True}
    state.layers = 1
    state.epoch = 2
    state.maps = tuple(tuple(tuple(owner) for owner in mapping) for mapping in maps)
    tables = prepare_residency(state.maps)
    state.future = SimpleNamespace(result=lambda: (state.epoch, tables, 0, 1))
    raw = [[[0, 1, 9]]]
    budget = {"prompt_finish_completed_ns": 5, "prompt_finish_ready_ns": 1}
    selected, _found = state.book((raw, raw), maps, True, budget)
    assert selected == [resident_rows(raw[0], maps[0])]
