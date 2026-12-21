"""CPU-only equivalence checks for cached resident route booking."""

import copy
import json
import random
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt import zero_stall_trace as routes
from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan


@pytest.mark.parametrize(
    "mapping,rows,want",
    [
        ([[8, None, 2], [6, 0], [4, 2], []], [[10, 0, 11, 2]], [[4, 0, 6, 2]]),
        ([[5, 3], [1, None], [7], []], [[9, 3, 9, 1]], [[5, 3, 7, 1]]),
        ([[5, 3], [1, None], [7], []], [[None, 1, 3]], [[5, 1, 3]]),
        ([[5, 3], [1, None], [7], []], [[3, 3, 1, 7], []], [[3, 3, 1, 7], []]),
        ([[], [None], [], []], [], []),
        ([[], [None], [], []], [[]], [[]]),
    ],
)
def test_cached_rows_keep_ascending_spares_excluding_every_original_pick(mapping, rows, want):
    # Missing picks before resident picks must not consume those later picks.
    assert routes.resident_rows(rows, mapping, cache=True) == want


@pytest.mark.parametrize("cache", [False, True])
def test_exhausted_spares_preserve_stop_iteration(cache):
    with pytest.raises(StopIteration):
        routes.resident_rows([[8, 1, 8, 3]], [[1, 3], [], [], []], cache=cache)


def test_cached_rows_match_reference_over_owner_layouts_and_duplicates():
    rng = random.Random(71)
    for count in (6, 13, 52, 384):
        for _ in range(20):
            experts = rng.sample(range(384), count)
            rng.shuffle(experts)
            mapping = [experts[owner::4] + [None] for owner in range(4)]
            mapping[0] += experts[:2]
            rows = [[rng.randrange(384) for _ in range(6)] for _ in range(9)]
            before = copy.deepcopy((mapping, rows))
            assert routes.resident_rows(rows, mapping, cache=True) == routes.resident_rows(rows, mapping)
            assert (mapping, rows) == before


def test_content_cache_survives_mutation_rollback_and_old_snapshot():
    mapping = [[1, 3], [5, None], [7], []]
    snapshot = tuple(tuple(owner) for owner in mapping)
    rows = [[9, 1, 3]]
    assert routes.resident_rows(rows, mapping, cache=True) == [[5, 1, 3]]
    mapping[1][0] = 0
    assert routes.resident_rows(rows, mapping, cache=True) == [[0, 1, 3]]
    assert routes.resident_rows(rows, snapshot, cache=True) == [[5, 1, 3]]
    mapping[1][0] = 5
    assert routes.resident_rows(rows, mapping, cache=True) == [[5, 1, 3]]
    result = routes.resident_rows(rows, mapping, cache=True)
    result[0][0] = 99
    assert routes.resident_rows(rows, mapping, cache=True) == [[5, 1, 3]]


def test_all_resident_rows_copy_directly_without_requiring_a_spare_sort():
    # Sorting is unnecessary for a resident row, including maps without a total order.
    mapping = [[1, "resident"], [None], [], []]
    rows = [["resident", 1, 1], []]
    result = routes.resident_rows(rows, mapping, cache=True)
    assert result == rows
    assert all(a is not b for a, b in zip(result, rows))
    with pytest.raises(TypeError):
        routes.resident_rows([["missing"]], mapping, cache=True)


def test_unsortable_original_resident_pick_does_not_block_comparable_spares():
    mapping = [[1, 3, "resident"], [None], [], []]
    rows = [["resident", 9]]
    assert routes.resident_rows(rows, mapping) == [["resident", 1]]
    assert routes.resident_rows(rows, mapping, cache=True) == [["resident", 1]]


def test_cache_reuses_immutable_map_analysis_and_remains_bounded():
    routes._resident_book.cache_clear()
    routes._resident_order.cache_clear()
    mapping = [[3, 1], [5], [7], []]
    for _ in range(10):
        assert routes.resident_rows([[9, 1, 3]], copy.deepcopy(mapping), cache=True) == [[5, 1, 3]]
    membership = routes._resident_book(tuple(tuple(owner) for owner in mapping))
    assert membership == frozenset((1, 3, 5, 7))
    assert isinstance(membership, frozenset)
    assert routes._resident_order(membership) == (1, 3, 5, 7)
    assert routes._resident_book.cache_info().misses == 1
    assert routes._resident_order.cache_info().misses == 1
    for expert in range(256):
        routes.resident_rows([[999]], [[expert], [], [], []], cache=True)
    assert routes._resident_book.cache_info().currsize <= 128
    assert routes._resident_order.cache_info().currsize <= 128


def make_plan(maps, *, rolling=False):
    plan = object.__new__(RowPlan)
    plan.card_slices = plan.route_check = True
    plan.prefill, plan.position = False, 10
    plan.route_totals = dict(passes=0, faults=0)
    plan._stands_logged = True
    # Rolling booking must use the body's captured map, even after publication advances.
    plan.views = (
        [SimpleNamespace(residency=[list(range(384))]) for _ in maps]
        if rolling
        else [SimpleNamespace(residency=mapping) for mapping in maps]
    )
    plan.pager = SimpleNamespace(token_residency=lambda layers: maps[:layers], _token_versions=[3] * len(maps))
    return plan


@pytest.mark.parametrize("rolling", [False, True])
@pytest.mark.parametrize("consumed", [0, 1, 2, 3])
def test_book_routes_preserves_full_rows_diagnostics_and_consumed_misses(monkeypatch, capsys, rolling, consumed):
    maps = [[[0, 2, None], [4, 6], [8, 9], []], [list(range(384))]]
    true = [
        [[10, 0, 11, 2, 12, 13], [0, 2, 4, 6, 8, 9], [14, 0, 2, 4, 6, 8]],
        [[0, 96, 192, 288, 1, 97]] * 3,
    ]
    device = copy.deepcopy(true)
    device[0][0] = [0, 2, 4, 6, 8, 9]
    expected = [
        [[4, 0, 6, 2, 8, 9], [0, 2, 4, 6, 8, 9], [9, 0, 2, 4, 6, 8]],
        [[0, 96, 192, 288, 1, 97]] * 3,
    ]
    monkeypatch.setenv("QWEN38_DS41_EXPERT_BALANCE", "1")
    results = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("QWEN38_DS41_ROUTE_BOOK_CACHE", enabled)
        plan = make_plan(maps, rolling=rolling)
        assert plan.book_routes([true, device], 2, rolling) == 1
        assert plan.true is true
        assert plan.selected_picks == expected
        assert plan.row_misses(consumed) == (0, 4, 4, 5)[consumed]
        assert plan.route_totals == dict(passes=1, faults=1)
        output = capsys.readouterr().out.splitlines()
        fault = json.loads(
            next(line.removeprefix("ROUTE_FAULT ") for line in output if line.startswith("ROUTE_FAULT "))
        )
        assert (fault["layer"], fault["row"], fault["expert"], fault["version"]) == (0, 2, 14, 3)
        assert any(line.startswith("EXPERT_BALANCE ") for line in output)
        results.append(output)
    assert results[0] == results[1]


@pytest.mark.parametrize("flag", [None, "0", "invalid"])
def test_book_routes_cache_is_opt_in(monkeypatch, flag):
    routes._resident_book.cache_clear()
    if flag is None:
        monkeypatch.delenv("QWEN38_DS41_ROUTE_BOOK_CACHE", raising=False)
    else:
        monkeypatch.setenv("QWEN38_DS41_ROUTE_BOOK_CACHE", flag)
    plan = make_plan([[[0, 1, 2, 3, 4, 5]]])
    raw = [[[0, 1, 2, 3, 4, 5]]]
    assert plan.book_routes([raw, raw], 1, False) == 0
    assert plan.true is raw
    assert plan.selected_picks == raw
    assert routes._resident_book.cache_info().currsize == 0
    monkeypatch.setenv("QWEN38_DS41_ROUTE_BOOK_CACHE", "1")
    assert plan.book_routes([raw, raw], 1, False) == 0
    assert routes._resident_book.cache_info().currsize == 1


def test_non_sliced_routes_keep_readback_fields_without_cache(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_ROUTE_BOOK_CACHE", "1")
    plan = object.__new__(RowPlan)
    plan.card_slices = False
    selected, true = [[[1]]], [[[2]]]
    assert plan.book_routes([selected, true], 1, True) == 0
    assert plan.selected_picks is selected
    assert plan.true is true
