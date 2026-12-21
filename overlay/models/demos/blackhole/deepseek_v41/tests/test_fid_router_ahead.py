"""Router-ahead idle prefetch. The device matmul is not run here.

The switch is off unless a test sets both QWEN38_DS41_FID_PREFETCH=idle and
QWEN38_DS41_FID_PREFETCH_ROUTER=1. These tests cover the host score, the id
parse, and the enqueue. They do not import the device runtime.
"""

import os
from time import sleep
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tests.test_fid_prefetch import _stop
from models.demos.blackhole.deepseek_v41.tests.test_zero_stall_pager import make
from models.demos.blackhole.deepseek_v41.tt import fid_prefetch as pref
from models.demos.blackhole.deepseek_v41.tt.fid_layer_read import LayerBatch, read_together
from models.demos.blackhole.deepseek_v41.tt.fid_prefetch import (
    ROUTER_PRIORITY,
    drain_idle,
    enqueue_idle,
    fresh_router_ids,
    note_demand,
    note_installed,
    note_router_read,
    prefetch_lead,
    reset_idle,
)
from models.demos.blackhole.deepseek_v41.tt.fid_router_ahead import (
    install_router_ahead,
    parse_id_rows,
    read_fid_layers,
    score_gate,
)
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS
from models.demos.blackhole.deepseek_v41.tt.moe_router import router_tail_reference

_COUNTERS = (
    "prefetch_enqueued",
    "prefetch_issued",
    "prefetch_hits",
    "prefetch_wasted",
    "prefetch_dropped",
    "prefetch_router_ids",
    "prefetch_hits_router",
    "prefetch_router_ms",
)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for key in list(os.environ):
        if key.startswith("QWEN38_DS41_FID_"):
            monkeypatch.delenv(key, raising=False)
    reset_idle()
    before = {name: getattr(COUNTERS, name) for name in _COUNTERS}
    yield
    reset_idle()
    for name, value in before.items():
        setattr(COUNTERS, name, value)


def _idle_router(monkeypatch, lead=None, budget=None):
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH", "idle")
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_ROUTER", "1")
    if lead is not None:
        monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_LEAD", str(lead))
    if budget is not None:
        monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_BUDGET", str(budget))


def test_score_gate_matches_the_served_tail():
    torch.manual_seed(0)
    weight = torch.randn(384, 5120)
    bias = torch.randn(384)
    row = torch.randn(5120)
    picks = score_gate(row, weight, bias)
    logits = row.float().reshape(1, -1) @ weight.float().T
    _weights, reference = router_tail_reference(logits, bias.reshape(1, -1))
    assert picks == [int(expert) for expert in reference.reshape(-1).tolist()]


def test_score_gate_breaks_ties_toward_the_lower_id():
    weight = torch.zeros(4, 2)
    weight[0] = torch.tensor([1.0, 0.0])
    weight[2] = torch.tensor([1.0, 0.0])
    weight[1] = torch.tensor([0.0, 0.1])
    weight[3] = torch.tensor([-1.0, 0.0])
    picks = score_gate(torch.tensor([3.0, 0.0]), weight, torch.zeros(4), top_k=2)
    assert picks == [0, 2]


def test_parse_drops_sentinels_and_maps_the_lead():
    rows = [
        [1, 1, 50, 400, -1, 2],
        [511, 511, 511, 511, 511, 511],
        [3, 4, 5, 6, 7, 8],
    ]
    found, valid = parse_id_rows(rows, 2, 4)
    assert found == [(2, [1, 50, 2])]
    assert valid == 3
    middle = [
        [10, 11, 12, 13, 14, 15],
        [511, 511, 511, 511, 511, 511],
        [20, 21, 22, 23, 24, 25],
    ]
    found, valid = parse_id_rows(middle, 1, 4)
    assert found == [(1, [10, 11, 12, 13, 14, 15]), (3, [20, 21, 22, 23, 24, 25])]
    assert valid == 12


def test_fresh_ids_skip_bools_duplicates_and_the_pad():
    assert fresh_router_ids([True, 1, 1.5, "no", 400, -1], {1}) == []
    assert fresh_router_ids([2, True, 2, 3], ()) == [2, 3]


def test_lead_defaults_to_one_and_clamps(monkeypatch):
    assert prefetch_lead() == 1
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_LEAD", "0")
    assert prefetch_lead() == 1
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_LEAD", "-3")
    assert prefetch_lead() == 1
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_LEAD", "4")
    assert prefetch_lead() == 4


def test_off_path_hides_counters_and_installs_nothing(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.fidelity import router_prefetch_enabled

    assert router_prefetch_enabled() is False
    assert "prefetch_router_ids" not in COUNTERS.as_dict()
    plan = SimpleNamespace(prefill=False, rows=1)
    assert install_router_ahead(plan) is None
    assert plan._router_ahead is None
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_ROUTER", "1")
    assert router_prefetch_enabled() is False
    assert "prefetch_router_ms" not in COUNTERS.as_dict()
    note_router_read(6, 1.5)
    assert COUNTERS.prefetch_router_ids == 0
    assert COUNTERS.prefetch_router_ms == 0.0
    _idle_router(monkeypatch)
    prefill = SimpleNamespace(prefill=True, views=[object()], rows=4)
    assert install_router_ahead(prefill) is None
    assert prefill._router_ahead is None
    empty = SimpleNamespace(prefill=False, views=[], rows=1)
    assert install_router_ahead(empty) is None


def test_counters_appear_only_when_both_switches_are_on(monkeypatch):
    _idle_router(monkeypatch)
    snapshot = COUNTERS.as_dict()
    assert snapshot["prefetch_router_ids"] == 0
    assert snapshot["prefetch_hits_router"] == 0
    assert snapshot["prefetch_router_ms"] == 0.0
    note_router_read(6, 1.5)
    assert COUNTERS.prefetch_router_ids == 6
    assert COUNTERS.prefetch_router_ms == 1.5


def test_router_ids_drain_ahead_of_history_and_split_the_hit(monkeypatch):
    _idle_router(monkeypatch)
    assert enqueue_idle(0, [10], "history", 1.0) == 1
    assert enqueue_idle(1, [11], "router", ROUTER_PRIORITY) == 1
    assert ROUTER_PRIORITY > 1.0
    assert drain_idle(1) == [(1, 11)]
    note_installed(1, 11)
    assert note_demand(1, 11) is True
    assert COUNTERS.prefetch_hits == 1
    assert COUNTERS.prefetch_hits_router == 1

    reset_idle()
    for name in _COUNTERS:
        setattr(COUNTERS, name, 0)
    assert enqueue_idle(0, [7], "history", 1.0) == 1
    assert enqueue_idle(0, [7], "router", ROUTER_PRIORITY) == 0
    assert drain_idle(1) == [(0, 7)]
    note_installed(0, 7)
    assert note_demand(0, 7) is True
    assert COUNTERS.prefetch_hits == 1
    assert COUNTERS.prefetch_hits_router == 1

    reset_idle()
    for name in _COUNTERS:
        setattr(COUNTERS, name, 0)
    assert enqueue_idle(0, [8], "history", 1.0) == 1
    note_installed(0, 8)
    assert note_demand(0, 8) is True
    assert COUNTERS.prefetch_hits == 1
    assert COUNTERS.prefetch_hits_router == 0

    reset_idle()
    for name in _COUNTERS:
        setattr(COUNTERS, name, 0)
    note_installed(0, 3)
    assert note_demand(0, 3) is True
    assert COUNTERS.prefetch_hits == 1
    assert COUNTERS.prefetch_hits_router == 0


def test_layer_batch_read_is_one_wait():
    batch = LayerBatch(2, 3, fill=0)
    batch.stash(1, [4, 5, 6])
    assert batch.pull() == [[0, 0, 0], [4, 5, 6]]
    calls = []
    batch.bind(lambda: calls.append(1) or [9, 8, 7, 6, 5, 4])
    waits = []
    batch.on_wait = waits.append
    other = LayerBatch(1, 1, fill=1)
    other.on_wait = waits.append
    rows, elapsed = read_together([batch, other])
    assert rows == [[[9, 8, 7], [6, 5, 4]], [[1]]]
    assert calls == [1]
    assert waits == [elapsed, elapsed]
    assert read_together([]) == ([], 0.0)
    short = LayerBatch(2, 3, fill=0)
    short.bind(lambda: [1, 2])
    with pytest.raises(ValueError):
        short.pull()


def test_read_fid_layers_offers_ids_from_one_buffer(monkeypatch):
    _idle_router(monkeypatch)

    class Ahead:
        def __init__(self, rows):
            self.n_layers = len(rows)
            self.lead = 1
            self._rows = rows
            self.batch = None

        def bind_reader(self, plan):
            self.batch = LayerBatch(self.n_layers, 6, fill=511)
            self.batch.bind(lambda: self._rows)

    offered = []
    plan = SimpleNamespace(
        _router_ahead=Ahead([[1, 2, 3, 4, 5, 6], [511, 511, 511, 511, 511, 511]]),
        _fid_layer_batches=[],
        store={"router_ids": object()},
        pager=SimpleNamespace(offer_router=lambda predictions: offered.append(predictions) or 1),
    )
    assert read_fid_layers(plan) == [(1, [1, 2, 3, 4, 5, 6])]
    assert offered == [[(1, [1, 2, 3, 4, 5, 6])]]
    assert COUNTERS.prefetch_router_ids == 6
    assert COUNTERS.prefetch_router_ms >= 0.0

    pulled = []
    extra = LayerBatch(1, 2, fill=0)
    extra.bind(lambda: pulled.append(1) or [[3, 4]])
    missed = SimpleNamespace(
        _router_ahead=Ahead([[1, 2, 3, 4, 5, 6]]),
        _fid_layer_batches=[extra],
        store={},
        pager=SimpleNamespace(offer_router=lambda predictions: offered.append(predictions)),
    )
    before = COUNTERS.prefetch_router_ids
    assert read_fid_layers(missed) == []
    assert pulled == [1]
    assert COUNTERS.prefetch_router_ids == before
    assert offered == [[(1, [1, 2, 3, 4, 5, 6])]]


def test_pager_queues_router_ids_above_residents_and_does_not_copy(monkeypatch):
    _idle_router(monkeypatch, budget=0)
    backend, pager = make()
    try:
        issued = COUNTERS.prefetch_issued
        assert pager.offer_router([(0, [1, 50, 50, 51, 999])]) == 2
        with pref._LOCK:
            queued = {(item[3], item[4], item[5], item[0]) for item in pref._items}
        assert queued == {(0, 50, "router", 2.0), (0, 51, "router", 2.0)}
        sleep(0.2)
        assert COUNTERS.prefetch_issued == issued
    finally:
        _stop(backend, pager)


def test_pager_offer_is_inert_without_both_switches(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH", "idle")
    backend, pager = make()
    try:
        assert pager.offer_router([(0, [50])]) == 0
        with pref._LOCK:
            assert pref._items == []
    finally:
        _stop(backend, pager)
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_ROUTER", "1")
    monkeypatch.delenv("QWEN38_DS41_FID_PREFETCH", raising=False)
    backend, pager = make()
    try:
        assert pager.offer_router([(0, [50])]) == 0
        with pref._LOCK:
            assert pref._items == []
    finally:
        _stop(backend, pager)
