"""One device copy for the per-layer side channels.

Hidden live and router-ahead each read a small buffer at the end of a decode
token. With both switches on, those buffers were packed on device and the host
reads the pack once. Either switch alone is still one read of its own buffer.
Both off does not read. No new switch: the two existing ones stay independent.
"""

import os
from time import sleep
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.fid_layer_read import (
    LayerBatch,
    bf16_words_to_array,
    flat_words,
    float_to_bf16_words,
    split_side_wait,
)
from models.demos.blackhole.deepseek_v41.tt.fid_router_ahead import RouterAhead, pack_fid_side
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS
from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

_KEPT = (
    "fid_side_reads",
    "evict_hidden_readback_ms",
    "prefetch_router_ms",
    "prefetch_router_ids",
)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for key in list(os.environ):
        if key.startswith("QWEN38_DS41_FID_"):
            monkeypatch.delenv(key, raising=False)
    before = {name: getattr(COUNTERS, name) for name in _KEPT}
    yield
    for name, value in before.items():
        setattr(COUNTERS, name, value)


def _hidden_on(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "hidden")
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT_HIDDEN_LIVE", "1")


def _router_on(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH", "idle")
    monkeypatch.setenv("QWEN38_DS41_FID_PREFETCH_ROUTER", "1")


def _plan(read):
    offered = []
    plan = SimpleNamespace(
        prefill=False,
        layers=2,
        store={},
        _router_ahead=None,
        _fid_layer_batches=[],
        _fid_hidden_batch=None,
        _raw_hidden=None,
        read=read,
        pager=SimpleNamespace(offer_router=lambda predictions: offered.append(predictions) or 1),
    )
    plan._fid_read_side = RowPlan._fid_read_side.__get__(plan)
    plan._fid_read_hidden = RowPlan._fid_read_hidden.__get__(plan)
    return plan, offered


def test_wait_splits_by_payload_bytes_and_bf16_bits_round_trip():
    hidden_ms, router_ms = split_side_wait(10.0, 1, 2)
    assert hidden_ms + router_ms == 10.0
    assert hidden_ms == pytest.approx(10.0 / 3.0)
    assert split_side_wait(0.0, 4, 4) == (0.0, 0.0)
    assert split_side_wait(5.0, 0, 4) == (0.0, 5.0)
    assert split_side_wait(5.0, 4, 0) == (5.0, 0.0)
    values = np.array([0.0, 1.0, -2.0, 0.5], dtype=np.float32)
    back = bf16_words_to_array(float_to_bf16_words(values), 1, 4)
    assert np.array_equal(back.reshape(-1), values)
    # A signed 16-bit view of the same bits still masks back to the word.
    assert flat_words([-16384]) == [0xC000]


def test_pack_is_a_no_op_unless_both_buffers_exist():
    kept = []
    plan = SimpleNamespace(store={}, keep=lambda *args: kept.append(args))
    assert pack_fid_side(plan) is False
    plan.store = {"hidden_proj": object()}
    assert pack_fid_side(plan) is False
    plan.store = {"router_ids": object()}
    assert pack_fid_side(plan) is False
    assert kept == []


def test_side_counter_is_hidden_until_a_switch_is_on(monkeypatch):
    assert "fid_side_reads" not in COUNTERS.as_dict()
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "hidden")
    assert "fid_side_reads" not in COUNTERS.as_dict()
    _hidden_on(monkeypatch)
    assert COUNTERS.as_dict()["fid_side_reads"] == 0
    monkeypatch.delenv("QWEN38_DS41_FID_EVICT_HIDDEN_LIVE", raising=False)
    monkeypatch.delenv("QWEN38_DS41_FID_EVICT", raising=False)
    assert "fid_side_reads" not in COUNTERS.as_dict()
    _router_on(monkeypatch)
    assert COUNTERS.as_dict()["fid_side_reads"] == 0


def test_both_off_does_not_read(monkeypatch):
    reads = []
    plan, offered = _plan(lambda tensor: reads.append(tensor) or None)
    plan.store = {"hidden_proj": "H", "router_ids": "R", "fid_side": "P"}
    plan._router_ahead = RouterAhead(2, 1, 1)
    plan._fid_hidden_batch = LayerBatch(2, 128, fill=0.0)
    plan._fid_layer_batches = [plan._fid_hidden_batch]
    before = COUNTERS.fid_side_reads
    hidden_ms = COUNTERS.evict_hidden_readback_ms
    router_ms = COUNTERS.prefetch_router_ms
    plan._fid_read_side()
    assert reads == []
    assert offered == []
    assert plan._raw_hidden is None
    assert COUNTERS.fid_side_reads == before
    assert COUNTERS.evict_hidden_readback_ms == hidden_ms
    assert COUNTERS.prefetch_router_ms == router_ms


def test_hidden_alone_is_one_read(monkeypatch):
    _hidden_on(monkeypatch)
    reads = []

    def read(tensor):
        reads.append(tensor)
        sleep(0.01)
        return torch.arange(2 * 128, dtype=torch.float32).reshape(1, 1, 2, 128)

    plan, offered = _plan(read)
    plan.store = {"hidden_proj": "H", "router_ids": "R"}
    plan._fid_hidden_batch = LayerBatch(2, 128, fill=0.0)
    plan._fid_layer_batches = [plan._fid_hidden_batch]
    before = COUNTERS.fid_side_reads
    router_ms = COUNTERS.prefetch_router_ms
    hidden_ms = COUNTERS.evict_hidden_readback_ms
    plan._fid_read_side()
    assert reads == ["H"]
    assert offered == []
    assert plan._raw_hidden.shape == (2, 128)
    assert plan._raw_hidden[0, 1] == pytest.approx(1.0)
    assert COUNTERS.fid_side_reads == before + 1
    assert COUNTERS.evict_hidden_readback_ms > hidden_ms
    assert COUNTERS.prefetch_router_ms == router_ms


def test_router_alone_is_one_read(monkeypatch):
    _router_on(monkeypatch)
    reads = []
    raw = torch.tensor(
        [[1, 2, 3, 4, 5, 6], [511, 511, 511, 511, 511, 511]],
        dtype=torch.int32,
    )

    def read(tensor):
        reads.append(tensor)
        sleep(0.01)
        return raw

    plan, offered = _plan(read)
    plan.store = {"router_ids": "R", "hidden_proj": "H"}
    plan._router_ahead = RouterAhead(2, 1, 1)
    before = COUNTERS.fid_side_reads
    hidden_ms = COUNTERS.evict_hidden_readback_ms
    router_ms = COUNTERS.prefetch_router_ms
    ids = COUNTERS.prefetch_router_ids
    plan._fid_read_side()
    assert reads == ["R"]
    assert offered == [[(1, [1, 2, 3, 4, 5, 6])]]
    assert plan._raw_hidden is None
    assert COUNTERS.fid_side_reads == before + 1
    assert COUNTERS.prefetch_router_ids == ids + 6
    assert COUNTERS.prefetch_router_ms > router_ms
    assert COUNTERS.evict_hidden_readback_ms == hidden_ms


def test_both_on_is_one_read_and_the_wait_is_split(monkeypatch):
    _hidden_on(monkeypatch)
    _router_on(monkeypatch)
    layers, rows = 2, 2
    hidden = np.zeros((layers, 128), dtype=np.float32)
    hidden[0, 0] = 1.0
    hidden[0, 1] = -2.0
    hidden[1, 3] = 0.5
    ids = np.full((layers, rows, 6), 511, dtype=np.int64)
    ids[0, 0] = [1, 2, 3, 4, 5, 6]
    h_words = float_to_bf16_words(hidden)
    r_words = ids.reshape(-1).astype(np.uint16)
    packed = torch.from_numpy(np.concatenate([h_words, r_words]).astype(np.int32).copy()).reshape(1, 1, 1, -1)
    reads = []

    def read(tensor):
        reads.append(tensor)
        sleep(0.02)
        return packed

    plan, offered = _plan(read)
    plan._router_ahead = RouterAhead(layers, rows, 1)
    plan._fid_hidden_batch = LayerBatch(layers, 128, fill=0.0)
    plan._fid_layer_batches = [plan._fid_hidden_batch]
    plan._fid_side_words = (int(h_words.size), int(r_words.size))
    plan.store = {"fid_side": "P", "hidden_proj": "H", "router_ids": "R"}
    before = COUNTERS.fid_side_reads
    hidden_ms = COUNTERS.evict_hidden_readback_ms
    router_ms = COUNTERS.prefetch_router_ms
    plan._fid_read_side()
    assert reads == ["P"]
    assert np.allclose(plan._raw_hidden, hidden)
    assert plan._fid_hidden_batch.pull()[0][0] == pytest.approx(1.0)
    assert plan._fid_hidden_batch.pull()[0][1] == pytest.approx(-2.0)
    assert reads == ["P"]
    assert offered == [[(1, [1, 2, 3, 4, 5, 6])]]
    assert COUNTERS.fid_side_reads == before + 1
    hidden_delta = COUNTERS.evict_hidden_readback_ms - hidden_ms
    router_delta = COUNTERS.prefetch_router_ms - router_ms
    assert hidden_delta > 0.0 and router_delta > 0.0
    assert hidden_delta / router_delta == pytest.approx(h_words.size / r_words.size)


def test_both_on_without_a_pack_does_not_read_twice(monkeypatch):
    _hidden_on(monkeypatch)
    _router_on(monkeypatch)
    reads = []
    plan, _offered = _plan(lambda tensor: reads.append(tensor) or None)
    plan.store = {"hidden_proj": "H", "router_ids": "R"}
    plan._router_ahead = RouterAhead(2, 1, 1)
    with pytest.raises(RuntimeError, match="not packed"):
        plan._fid_read_side()
    assert reads == []


def test_encoder_hidden_read_is_not_a_decode_side_read(monkeypatch):
    _hidden_on(monkeypatch)
    reads = []

    def read(tensor):
        reads.append(tensor)
        return torch.arange(2 * 128, dtype=torch.float32).reshape(1, 1, 2, 128)

    plan, _offered = _plan(read)
    plan.store = {"encoder_hidden": "E"}
    before = COUNTERS.fid_side_reads
    hidden_ms = COUNTERS.evict_hidden_readback_ms
    plan._fid_read_hidden("encoder_hidden", 2)
    assert reads == ["E"]
    assert COUNTERS.fid_side_reads == before
    assert COUNTERS.evict_hidden_readback_ms > hidden_ms


def test_a_bad_span_is_not_split_as_a_read(monkeypatch):
    _hidden_on(monkeypatch)
    _router_on(monkeypatch)
    reads = []
    plan, _offered = _plan(lambda tensor: reads.append(tensor) or None)
    plan._router_ahead = RouterAhead(2, 1, 1)
    plan._fid_side_words = (1, 1)
    plan.store = {"fid_side": "P", "hidden_proj": "H", "router_ids": "R"}
    with pytest.raises(ValueError, match="span differs"):
        plan._fid_read_side()
    assert reads == []
