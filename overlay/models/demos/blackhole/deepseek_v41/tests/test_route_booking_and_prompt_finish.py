"""Route cache behavior with and without asynchronous prompt completion."""

import copy
import json
from types import SimpleNamespace

import pytest

CACHE = "QWEN38_DS41_ROUTE_BOOK_CACHE"
FINISH = "QWEN38_DS41_PROMPT_FINISH"


@pytest.mark.parametrize("cache_flag", (None, "0", "1"))
@pytest.mark.parametrize("finish_flag", (None, "0", "1"))
@pytest.mark.parametrize("check_routes", (False, True))
def test_actual_route_booking_composes_cache_and_prompt_finish(
    monkeypatch, capsys, cache_flag, finish_flag, check_routes
):
    from models.demos.blackhole.deepseek_v41.tt import zero_stall_trace as routes
    from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

    for flag, value in ((CACHE, cache_flag), (FINISH, finish_flag)):
        monkeypatch.delenv(flag, raising=False)
        if value is not None:
            monkeypatch.setenv(flag, value)
    for flag in ("QWEN38_DS41_PROMPT_FINISH_CONTROL", "QWEN38_DS41_HOST_ROLES",
                 "QWEN38_DS41_EXPERT_BALANCE", "DS41_EXPERT_BALANCE"):
        monkeypatch.delenv(flag, raising=False)

    # Use identical reserved maps for each option. Ordering, duplicate residents,
    # duplicate picks and missing picks before later resident picks matter.
    maps = (
        ((9, None, 1, 7), (3, 2, 8, 6), (0, 5, 4, 4), ()),
        ((18, 12, 10), (17, None, 11), (16, 15, 14), (13,)),
    )
    raw = [
        [[99, 1, 98, 7, 97, 3], [99, 99, 1, 1, 7, 7]],
        [[88, 12, 10, 17, 11, 16], [18, 12, 10, 17, 11, 16]],
    ]
    device = [
        [[99, 2, 98, 7, 97, 3], [9, 1, 7, 3, 2, 8]],
        [[88, 12, 87, 17, 86, 16], [18, 12, 10, 17, 11, 16]],
    ]
    original = copy.deepcopy((maps, raw, device))
    expected = [routes.resident_rows(layer, mapping) for layer, mapping in zip(raw, maps)]
    expected_faults = routes.route_faults(device, maps) if check_routes else []
    if check_routes:
        assert expected_faults == [(0, 0, 99), (0, 0, 98), (0, 0, 97),
                                   (1, 0, 88), (1, 0, 87), (1, 0, 86)]
    routes._resident_book.cache_clear()
    routes._resident_order.cache_clear()

    plan = RowPlan.__new__(RowPlan)
    plan.prefill = plan.card_slices = True
    plan.route_check = check_routes
    plan.position, plan.layers, plan.encoder_layers = 32, 2, 2
    plan.budget = {}
    plan._stands_logged = True
    plan.route_totals = dict(passes=0, faults=0)
    snapshots, events = [], []

    def residency(layers):
        snapshots.append(layers)
        return maps[:layers]

    plan.pager = SimpleNamespace(publication_mode="rolling", token_residency=residency,
                                 _token_versions=(10, 11))

    def note_faults(found):
        events.append(("faults", list(found)))
        RowPlan.note_route_faults(plan, found)

    def note_balance(picks, used_maps):
        events.append(("balance", picks, used_maps))
        RowPlan.note_expert_balance(plan, picks, used_maps)

    plan.note_route_faults = note_faults
    plan.note_expert_balance = note_balance
    try:
        plan.prepare_prompt_finish(32, encoder=False)
        if finish_flag is None:
            assert not hasattr(plan, "_prompt_finish")
            assert plan.budget == {}
        else:
            assert plan._prompt_finish.control["enabled"] is (finish_flag == "1")
        plan.prompt_finish_ready()
        plan.prompt_finish_completed()
        assert plan.book_routes([raw, device], 2, True) == len(expected_faults)
        assert plan.true is raw
        assert plan.selected_picks == expected
        assert events == [("faults", expected_faults), ("balance", raw, maps)]
        assert snapshots == ([2, 2] if finish_flag == "1" else [2])
        assert plan.route_totals == dict(passes=int(check_routes), faults=len(expected_faults))
        assert (maps, raw, device) == original
        # A live PromptFinish owns booking, so an enabled cache must not cause
        # an extra discarded resident_rows computation before its result.
        assert routes._resident_book.cache_info().currsize == (
            2 if cache_flag == "1" and finish_flag is None else 0
        )
        lines = capsys.readouterr().out.splitlines()
        faults = [json.loads(line.removeprefix("ROUTE_FAULT "))
                  for line in lines if line.startswith("ROUTE_FAULT ")]
        assert [(f["layer"], f["row"], f["expert"]) for f in faults] == expected_faults
        assert [f["version"] for f in faults] == [10 if layer == 0 else 11
                                                 for layer, _, _ in expected_faults]
        if finish_flag is not None:
            assert plan._prompt_finish.future is None
            assert plan._prompt_finish.maps is None
    finally:
        if hasattr(plan, "_prompt_finish"):
            plan._prompt_finish.close()
        routes._resident_book.cache_clear()
        routes._resident_order.cache_clear()
