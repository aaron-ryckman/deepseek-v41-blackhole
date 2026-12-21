# SPDX-License-Identifier: Apache-2.0
"""Slice ring selection, speculative Engram lookups and memory advice."""

import ast
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt import engram
from models.demos.blackhole.deepseek_v41.tt.card_slices import slice_ring_options
from models.demos.blackhole.deepseek_v41.tt.engram_hash_last import (
    cancel_early_lookup,
    hash_last_hook,
    notify_last_markov,
    offer,
    reuse_early_lookup,
)
from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    COUNTERS,
    active_flags,
    note_memory_pass,
    note_engram_advise_batch,
    note_engram_advise_fallback,
    note_engram_hash_resubmit,
    note_engram_hash_reuse,
    note_slice_rings_apply,
    note_slice_rings_refuse,
    stats_enabled,
)

PACKAGE = "models.demos.blackhole.deepseek_v41.tt"
RINGS = "QWEN38_DS41_SLICE_RINGS"
HASH = "QWEN38_DS41_ENGRAM_HASH_LAST"
ADVISE = "QWEN38_DS41_ENGRAM_ADVISE"
REUSE = "QWEN38_DS41_ENGRAM_REUSE"
STATS = "QWEN38_DS41_FID_STATS"
DIRECT = "QWEN38_DS41_MOE_DIRECT_SLOT"
GRID = "QWEN38_DS41_MOE_SLICE_TILIZE_CORES"
MEMORY_NAMES = (
    "memory_slice_rings",
    "memory_slice_rings_apply",
    "memory_slice_rings_refuse",
    "memory_engram_hash_last",
    "memory_engram_hash_reuse",
    "memory_engram_hash_resubmit",
    "memory_engram_advise",
    "memory_engram_advise_batch",
    "memory_engram_advise_fallback",
)


def _clear(monkeypatch):
    for name in (RINGS, HASH, ADVISE, REUSE, STATS, DIRECT, GRID, "QWEN38_DS41_ENGRAM_GATHER"):
        monkeypatch.delenv(name, raising=False)


def _memory(monkeypatch):
    _clear(monkeypatch)
    return {name: getattr(COUNTERS, name) for name in MEMORY_NAMES}


def test_memory_counters_stay_hidden_until_their_switch_is_on(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    assert stats_enabled()
    assert not any(name.startswith("memory_") for name in COUNTERS.as_dict())
    flags = active_flags()
    assert RINGS not in flags and HASH not in flags and ADVISE not in flags
    note_memory_pass()
    note_slice_rings_apply()
    note_slice_rings_refuse()
    note_engram_hash_reuse()
    note_engram_hash_resubmit()
    note_engram_advise_batch()
    note_engram_advise_fallback()
    assert {name: getattr(COUNTERS, name) for name in MEMORY_NAMES} == before
    for name, value in ((RINGS, "0"), (HASH, "0"), (ADVISE, "0")):
        monkeypatch.setenv(name, value)
    note_memory_pass()
    assert {name: getattr(COUNTERS, name) for name in MEMORY_NAMES} == before
    assert not any(name.startswith("memory_") for name in COUNTERS.as_dict())
    monkeypatch.setenv(RINGS, "1")
    monkeypatch.setenv(HASH, "1")
    monkeypatch.setenv(ADVISE, "1")
    note_memory_pass()
    note_slice_rings_apply()
    note_slice_rings_refuse()
    note_engram_hash_reuse()
    note_engram_hash_resubmit()
    note_engram_advise_batch()
    note_engram_advise_fallback()
    shown = [name for name in COUNTERS.as_dict() if name.startswith("memory_")]
    assert shown == list(MEMORY_NAMES)
    for name in MEMORY_NAMES:
        assert getattr(COUNTERS, name) == before[name] + 1
    assert active_flags()[RINGS] == "1"
    assert active_flags()[HASH] == "1"
    assert active_flags()[ADVISE] == "1"
    monkeypatch.delenv(HASH, raising=False)
    monkeypatch.delenv(ADVISE, raising=False)
    shown = [name for name in COUNTERS.as_dict() if name.startswith("memory_")]
    assert shown == ["memory_slice_rings", "memory_slice_rings_apply", "memory_slice_rings_refuse"]
    monkeypatch.delenv(STATS, raising=False)
    assert not stats_enabled()
    note_memory_pass()
    note_slice_rings_apply()
    assert COUNTERS.memory_slice_rings == before["memory_slice_rings"] + 1
    assert COUNTERS.memory_slice_rings_apply == before["memory_slice_rings_apply"] + 1


def test_slice_rings_off_returns_the_same_options(monkeypatch):
    _clear(monkeypatch)
    options = {"fp32_dest_acc_en": True, "prefill_rings": 1}
    assert slice_ring_options(options, zero_fill=False) is options
    monkeypatch.setenv(RINGS, "0")
    assert slice_ring_options(options, zero_fill=False) is options
    assert options == {"fp32_dest_acc_en": True, "prefill_rings": 1}


def test_slice_rings_apply_copies_and_zero_fill_does_neither(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    monkeypatch.setenv(RINGS, "1")
    options = {"fp32_dest_acc_en": True, "prefill_rings": 1, "tilize_cores": 0, "helper_cores": False}
    updated = slice_ring_options(options, zero_fill=False)
    assert updated is not options
    assert updated["prefill_rings"] == 2
    assert options["prefill_rings"] == 1
    assert COUNTERS.memory_slice_rings_apply == before["memory_slice_rings_apply"] + 1
    assert COUNTERS.memory_slice_rings_refuse == before["memory_slice_rings_refuse"]
    skipped = slice_ring_options(options, zero_fill=True)
    assert skipped is options
    assert COUNTERS.memory_slice_rings_apply == before["memory_slice_rings_apply"] + 1
    assert COUNTERS.memory_slice_rings_refuse == before["memory_slice_rings_refuse"]


@pytest.mark.parametrize(
    "blocked",
    [
        {"direct_slot": True},
        {"tilize_cores": 2},
        {"helper_cores": True},
        {"direct_slot": True, "tilize_cores": 2, "helper_cores": True, "prefill_rings": 3},
    ],
)
def test_slice_rings_refuse_keeps_the_callers_options(monkeypatch, blocked):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    monkeypatch.setenv(RINGS, "1")
    options = {"fp32_dest_acc_en": True, **blocked}
    assert slice_ring_options(options, zero_fill=False) is options
    assert "prefill_rings" not in options or options["prefill_rings"] == blocked.get("prefill_rings")
    assert COUNTERS.memory_slice_rings_refuse == before["memory_slice_rings_refuse"] + 1
    assert COUNTERS.memory_slice_rings_apply == before["memory_slice_rings_apply"]


def _slice_run(monkeypatch):
    calls = []
    native = ModuleType("ttnn")
    native.bfloat16, native.bfloat4_b, native.uint8 = "bf16", "bf4", "u8"
    native.experimental = SimpleNamespace(
        moe_compute=lambda *args, **kwargs: calls.append((args, kwargs)) or [None] * 6
    )
    native.deallocate = lambda value: None
    ccl = ModuleType("ttnn.operations.ccl")
    ccl.MoEActivationFunction = SimpleNamespace(SILU_CLAMPED="silu")
    monkeypatch.setitem(sys.modules, "ttnn", native)
    monkeypatch.setitem(sys.modules, "ttnn.operations.ccl", ccl)
    path = Path(__file__).resolve().parents[1] / "tt/card_slices.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SliceBank")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "run")
    scope = dict(DROP=False, FILES=("w0_w1", "w2"), PER_OWNER=96, BANKS=8, os=os, __package__=PACKAGE)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    bank = SimpleNamespace(
        rows=1,
        rank=256,
        table=object(),
        store=SimpleNamespace(tile_bytes={"w0_w1": 576, "w2": 320}),
        buffers={"w0_w1": SimpleNamespace(dtype="bf4"), "w2": SimpleNamespace(dtype="u8")},
    )

    def run(shared, *, rows=5, zero_fill=False):
        scope["run"](bank, SimpleNamespace(dtype="bf16", shape=(1, rows, 5120)), object(), object(), object(), compute_options=shared, zero_fill=zero_fill)
        return calls[-1][1]

    return run


@pytest.mark.parametrize("rows", (5, 9))
def test_slice_run_applies_rings_without_touching_the_shared_dict(monkeypatch, rows):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    monkeypatch.setenv(RINGS, "1")
    monkeypatch.setenv(DIRECT, "0")
    monkeypatch.setenv(GRID, "0")
    run = _slice_run(monkeypatch)
    shared = {"fp32_dest_acc_en": True}
    kwargs = run(shared, rows=rows)
    assert kwargs["prefill_rings"] == 2
    assert kwargs.get("direct_slot", False) is False
    assert "helper_cores" not in kwargs
    assert shared == {"fp32_dest_acc_en": True}
    assert COUNTERS.memory_slice_rings_apply == before["memory_slice_rings_apply"] + 1
    assert COUNTERS.memory_slice_rings_refuse == before["memory_slice_rings_refuse"]


def test_slice_run_refuses_when_direct_slot_is_admitted(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    monkeypatch.setenv(RINGS, "1")
    monkeypatch.setenv(DIRECT, "1")
    monkeypatch.setenv(GRID, "2")
    run = _slice_run(monkeypatch)
    shared = {"fp32_dest_acc_en": True}
    kwargs = run(shared, rows=5)
    assert kwargs.get("direct_slot") is True
    assert kwargs.get("tilize_cores") == 2
    assert "prefill_rings" not in kwargs
    assert shared == {"fp32_dest_acc_en": True}
    assert COUNTERS.memory_slice_rings_refuse == before["memory_slice_rings_refuse"] + 1
    assert COUNTERS.memory_slice_rings_apply == before["memory_slice_rings_apply"]


def test_slice_run_zero_fill_and_caller_blocks_do_not_apply(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    monkeypatch.setenv(RINGS, "1")
    monkeypatch.setenv(DIRECT, "0")
    monkeypatch.setenv(GRID, "0")
    run = _slice_run(monkeypatch)
    shared = {"fp32_dest_acc_en": True}
    kwargs = run(shared, zero_fill=True)
    assert "prefill_rings" not in kwargs
    assert shared == {"fp32_dest_acc_en": True}
    blocked = {"fp32_dest_acc_en": True, "helper_cores": True}
    kwargs = run(blocked)
    assert kwargs.get("helper_cores") is True and "prefill_rings" not in kwargs
    assert blocked == {"fp32_dest_acc_en": True, "helper_cores": True}
    assert COUNTERS.memory_slice_rings_apply == before["memory_slice_rings_apply"]
    assert COUNTERS.memory_slice_rings_refuse == before["memory_slice_rings_refuse"] + 1


def test_slice_run_off_matches_the_direct_slot_call(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    monkeypatch.setenv(DIRECT, "1")
    monkeypatch.setenv(GRID, "0")
    run = _slice_run(monkeypatch)
    shared = {"fp32_dest_acc_en": True}
    kwargs = run(shared)
    assert kwargs.get("direct_slot") is True
    assert "prefill_rings" not in kwargs
    assert shared == {"fp32_dest_acc_en": True}
    assert COUNTERS.memory_slice_rings_apply == before["memory_slice_rings_apply"]
    assert COUNTERS.memory_slice_rings_refuse == before["memory_slice_rings_refuse"]


class _Drive:
    def __init__(self, width=32):
        self.cache = (torch.arange(width, dtype=torch.int64) + 1000).reshape(1, width)
        self.original = self.cache.clone()
        self.hash_state = SimpleNamespace(cache=self.cache)
        self.batch = None
        self._early_engram = None
        self.ensured = 0

    def ensure_hash_state(self):
        self.ensured += 1
        self.hash_state = SimpleNamespace(cache=self.cache)


def _plans(drive):
    submits = []

    def make(name):
        plan = SimpleNamespace(
            lookup_pipe=True,
            engram_deadlines=True,
            drive=drive,
            budget={},
            _layer_lookup=None,
            name=name,
        )

        def submit(tokens, position, plan=plan):
            assert drive.batch is None
            drive.batch = (plan.name, tuple(int(token) for token in tokens), int(position))
            plan._layer_lookup = drive.batch
            span = torch.tensor(list(tokens), dtype=torch.int64)
            drive.cache[0, position : position + len(tokens)] = span
            submits.append(drive.batch)

        def drain(plan=plan):
            if plan._layer_lookup is not None and drive.batch == plan._layer_lookup:
                drive.batch = None
            plan._layer_lookup = None

        plan._submit_lookup = submit
        plan.drain_layer_lookup = drain
        return plan

    def oneshot(tokens, position):
        out = drive.original.clone()
        if tokens:
            out[0, position : position + len(tokens)] = torch.tensor(list(tokens), dtype=torch.int64)
        return out

    def finish(plan, tokens, position):
        kept = reuse_early_lookup(plan, tokens, position)
        if not kept:
            plan._submit_lookup(list(tokens), position)
        return kept

    return make, submits, oneshot, finish


def test_engram_hash_off_does_not_submit_or_reuse(monkeypatch):
    _clear(monkeypatch)
    drive = _Drive()
    make, submits, _oneshot, finish = _plans(drive)
    plan = make("a")
    offer(plan, [1, 2, 3], 4)
    assert submits == [] and drive.batch is None and torch.equal(drive.cache, drive.original)
    assert finish(plan, [1, 2, 3], 4) is False
    assert submits == [("a", (1, 2, 3), 4)]
    monkeypatch.setenv(HASH, "0")
    drive.batch = None
    offer(plan, [4, 5], 8)
    assert len(submits) == 1
    assert hash_last_hook(plan, (7,), 4) is None


def test_engram_hash_reuses_an_exact_list_and_resubmits_a_change(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    monkeypatch.setenv(HASH, "1")
    drive = _Drive()
    make, submits, oneshot, finish = _plans(drive)
    short, long = make("short"), make("long")
    offer(short, [1, 2, 3], 4)
    assert finish(short, [1, 2, 3], 4) is True
    assert submits == [("short", (1, 2, 3), 4)]
    assert drive.batch == ("short", (1, 2, 3), 4)
    assert torch.equal(drive.cache, oneshot([1, 2, 3], 4))
    assert short.budget["lookup_pipe"] == 1 and short.budget["engram_lookup_ms"] == 0.0
    assert COUNTERS.memory_engram_hash_reuse == before["memory_engram_hash_reuse"] + 1

    drive2 = _Drive()
    make, submits, oneshot, finish = _plans(drive2)
    plan = make("a")
    offer(plan, [1, 2, 3], 4)
    offer(plan, [1, 2, 3, 4, 5], 4)
    assert submits == [("a", (1, 2, 3), 4), ("a", (1, 2, 3, 4, 5), 4)]
    assert drive2.batch[1] == (1, 2, 3, 4, 5)
    assert torch.equal(drive2.cache, oneshot([1, 2, 3, 4, 5], 4))
    assert finish(plan, [1, 2], 4) is False
    assert torch.equal(drive2.cache, oneshot([1, 2], 4))
    assert drive2.batch[1] == (1, 2)
    assert COUNTERS.memory_engram_hash_resubmit == before["memory_engram_hash_resubmit"] + 2


def test_engram_hash_extension_then_truncation_matches_one_shot(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(HASH, "1")
    drive = _Drive()
    make, _submits, oneshot, finish = _plans(drive)
    plan = make("a")
    offer(plan, [1, 2, 3], 4)
    offer(plan, [1, 2, 3, 4, 5], 4)
    assert finish(plan, [1, 2], 4) is False
    assert torch.equal(drive.cache, oneshot([1, 2], 4))
    other = _Drive()
    make, _submits, oneshot, finish = _plans(other)
    plan = make("a")
    offer(plan, [10, 11, 12, 13], 4)
    assert finish(plan, [20, 21, 22], 6) is False
    assert torch.equal(other.cache, oneshot([20, 21, 22], 6))
    moved = _Drive()
    make, _submits, oneshot, finish = _plans(moved)
    plan = make("a")
    offer(plan, [1, 2, 3], 4)
    assert finish(plan, [9, 8], 10) is False
    assert torch.equal(moved.cache, oneshot([9, 8], 10))


def test_engram_hash_steals_the_batch_and_cancel_restores(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(HASH, "1")
    drive = _Drive()
    make, submits, oneshot, finish = _plans(drive)
    owner, selected = make("owner"), make("selected")
    offer(owner, [1, 2, 3], 4)
    assert finish(selected, [1, 2, 3], 4) is True
    assert owner._layer_lookup is None
    assert selected._layer_lookup == drive.batch
    owner.drain_layer_lookup()
    assert drive.batch == ("owner", (1, 2, 3), 4)
    assert len(submits) == 1
    assert torch.equal(drive.cache, oneshot([1, 2, 3], 4))

    fresh = _Drive()
    make, _submits, _oneshot, _finish = _plans(fresh)
    plan = make("a")
    offer(plan, [1, 2, 3], 4)
    cancel_early_lookup(plan)
    assert fresh.batch is None and fresh._early_engram is None
    assert torch.equal(fresh.cache, fresh.original)
    cancel_early_lookup(plan)
    assert torch.equal(fresh.cache, fresh.original)

    again = _Drive()
    make, submits, _oneshot, _finish = _plans(again)
    plan = make("a")
    offer(plan, [1, 2, 3], 4)
    offer(plan, [1, 2, 3], 4)
    assert submits == [("a", (1, 2, 3), 4)]
    assert again.batch is not None


def test_engram_hash_failure_and_oversize_restore_the_cache(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(HASH, "1")
    drive = _Drive()
    plan = SimpleNamespace(
        lookup_pipe=True,
        engram_deadlines=True,
        drive=drive,
        budget={},
        _layer_lookup=None,
    )

    def submit(tokens, position):
        drive.cache[0, position : position + len(tokens)] = torch.tensor(list(tokens), dtype=torch.int64)
        plan._layer_lookup = ("live",)
        drive.batch = plan._layer_lookup
        raise RuntimeError("lookup failed")

    def drain():
        drive.batch = None
        plan._layer_lookup = None

    plan._submit_lookup = submit
    plan.drain_layer_lookup = drain
    with pytest.raises(RuntimeError, match="lookup failed"):
        offer(plan, [1, 2, 3], 4)
    assert drive._early_engram is None and drive.batch is None
    assert torch.equal(drive.cache, drive.original)

    wide = _Drive()
    make, submits, _oneshot, _finish = _plans(wide)
    plan = make("a")
    offer(plan, [1, 2, 3], 4)
    offer(plan, [9, 8, 7], 30)
    assert wide.batch is None and wide._early_engram is None
    assert torch.equal(wide.cache, wide.original)
    assert len(submits) == 1

    bare = _Drive()
    bare.hash_state = None
    make, submits, _oneshot, _finish = _plans(bare)
    plan = make("a")
    bare.hash_state = None
    offer(plan, [1, 2], 4)
    assert bare.ensured == 1 and bare.hash_state is not None and len(submits) == 1


def test_engram_hash_hook_uses_the_prefix_and_redraft_resubmits(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    monkeypatch.setenv(HASH, "1")
    drive = _Drive()
    make, submits, oneshot, _finish = _plans(drive)
    plan = make("a")
    assert hash_last_hook(SimpleNamespace(lookup_pipe=False, engram_deadlines=True), (7,), 4) is None
    plan.engram_deadlines = False
    assert hash_last_hook(plan, (7,), 4) is None
    plan.engram_deadlines = True
    first = hash_last_hook(plan, (7,), 4)
    first([1, 2])
    second = hash_last_hook(plan, (7, 1, 2), 4)
    second([3, 4])
    assert submits[-1] == ("a", (7, 1, 2, 3, 4), 4)
    assert torch.equal(drive.cache, oneshot([7, 1, 2, 3, 4], 4))
    assert COUNTERS.memory_engram_hash_resubmit == before["memory_engram_hash_resubmit"] + 1
    owner = SimpleNamespace()
    notify_last_markov(owner, [1, 2])
    seen = []
    owner._engram_hash_last = lambda wave: seen.append(list(wave))
    notify_last_markov(owner, [1, 2])
    assert seen == [[1, 2]]
    from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

    parked = _Drive()
    make, submits, oneshot, _finish = _plans(parked)
    plan = make("row")
    RowPlan.offer_early_engram(plan, [4, 5], 6)
    assert submits == [("row", (4, 5), 6)]
    assert torch.equal(parked.cache, oneshot([4, 5], 6))


class _Checkpoint:
    def __init__(self, *, packed=False, contiguous=True):
        weight = torch.arange(64).reshape(16, 4)
        if packed:
            weight = weight.to(torch.uint8)
        else:
            weight = weight.float().to(torch.float8_e4m3fn)
        self.weight = weight if contiguous else weight[:, ::2]
        self.scale = torch.tensor([[0.5, 0.25]] * 16)
        if not contiguous:
            self.scale = self.scale[:, :1]

    def tensor(self, name):
        return self.scale if name.endswith("scale") else self.weight


def _install_advice(monkeypatch, batched=None):
    monkeypatch.setattr(engram, "advise_random", lambda _tensor: None)
    monkeypatch.setattr(engram, "_gather_lib", lambda: None)
    monkeypatch.setattr(engram, "_advisory_lib", lambda: None, raising=False)
    row_calls = []
    batch_calls = []

    def gather(tensor, rows):
        if not rows:
            return tensor.new_empty((0, tensor.shape[-1]))
        if tensor.dtype == torch.float8_e4m3fn:
            return tensor.view(torch.uint8)[rows].view(tensor.dtype)
        return tensor[rows]

    def rows(*args):
        row_calls.append(tuple(args[2]))

    def default_batched(_weight, _scale, chosen):
        batch_calls.append(tuple(chosen))
        return 0

    monkeypatch.setattr(engram, "gather_rows", gather)
    monkeypatch.setattr(engram, "schedule_rows", rows)
    monkeypatch.setattr(engram, "schedule_rows_batched", batched or default_batched, raising=False)
    return row_calls, batch_calls


def _rows(monkeypatch, **checkpoint):
    return engram.EngramRows(_Checkpoint(**checkpoint), 1)


def test_engram_advise_off_uses_the_per_row_loop(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    row_calls, batch_calls = _install_advice(monkeypatch)
    baseline = _rows(monkeypatch)
    ids = torch.tensor([1, 2, 1], dtype=torch.int64)
    want = baseline.lookup(ids)
    assert batch_calls == [] and row_calls == [(1, 2, 1), (1, 2, 1)]
    monkeypatch.setenv(ADVISE, "0")
    row_calls.clear()
    off = _rows(monkeypatch)
    assert off.one_shot_advice is False and off.reuse is False and off.reuse_stats is None
    assert torch.equal(off.lookup(ids), want)
    assert batch_calls == [] and row_calls == [(1, 2, 1), (1, 2, 1)]
    assert COUNTERS.memory_engram_advise_batch == before["memory_engram_advise_batch"]
    assert COUNTERS.memory_engram_advise_fallback == before["memory_engram_advise_fallback"]


def test_engram_advise_one_shot_matches_the_per_row_bytes(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    row_calls, batch_calls = _install_advice(monkeypatch)
    ids = torch.tensor([[1, 2], [2, 4]], dtype=torch.int64)
    want = _rows(monkeypatch).lookup(ids)
    row_calls.clear()
    monkeypatch.setenv(ADVISE, "1")
    advised = _rows(monkeypatch)
    assert advised.one_shot_advice is True and advised.batch_advice is False and advised.reuse is False
    assert torch.equal(advised.lookup(ids), want)
    assert batch_calls == [(1, 2, 2, 4)] and row_calls == []
    assert advised.reuse_stats is None
    assert COUNTERS.memory_engram_advise_batch == before["memory_engram_advise_batch"] + 1
    assert COUNTERS.memory_engram_advise_fallback == before["memory_engram_advise_fallback"]
    empty = torch.empty(2, 0, 3, dtype=torch.int64)
    assert advised.lookup(empty).shape == (2, 0, 3, 4)
    assert batch_calls == [(1, 2, 2, 4)]
    assert COUNTERS.memory_engram_advise_batch == before["memory_engram_advise_batch"] + 1


def test_engram_advise_falls_back_only_for_a_stale_helper(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    row_calls, _batch_calls = _install_advice(monkeypatch)
    ids = torch.tensor([3, 1], dtype=torch.int64)
    want = _rows(monkeypatch).lookup(ids)
    row_calls.clear()

    def stale(_weight, _scale, chosen):
        raise RuntimeError(f"Stale Engram helper: missing symbol for {chosen}")

    monkeypatch.setattr(engram, "schedule_rows_batched", stale, raising=False)
    monkeypatch.setenv(ADVISE, "1")
    advised = _rows(monkeypatch)
    assert torch.equal(advised.lookup(ids), want)
    assert row_calls == [(3, 1), (3, 1)]
    assert COUNTERS.memory_engram_advise_fallback == before["memory_engram_advise_fallback"] + 1
    assert COUNTERS.memory_engram_advise_batch == before["memory_engram_advise_batch"]

    def other(_weight, _scale, _chosen):
        raise RuntimeError("disk full")

    monkeypatch.setattr(engram, "schedule_rows_batched", other, raising=False)
    advised = _rows(monkeypatch)
    with pytest.raises(RuntimeError, match="disk full"):
        advised.lookup(ids)
    assert COUNTERS.memory_engram_advise_fallback == before["memory_engram_advise_fallback"] + 1


def test_engram_advise_does_not_replace_reuse_or_a_noncontiguous_table(monkeypatch):
    before = _memory(monkeypatch)
    monkeypatch.setenv(STATS, "1")
    monkeypatch.setenv(ADVISE, "1")
    monkeypatch.setenv(REUSE, "1")
    row_calls, batch_calls = _install_advice(monkeypatch)
    reused = _rows(monkeypatch)
    assert reused.one_shot_advice is False and reused.batch_advice is True
    ids = torch.tensor([[[1, 2]]], dtype=torch.int64)
    first = reused.lookup(ids)
    assert torch.equal(reused.lookup(ids), first)
    assert batch_calls == [(1, 2)] and row_calls == []
    assert reused.reuse_stats["native_advice_calls"] == 1
    assert COUNTERS.memory_engram_advise_batch == before["memory_engram_advise_batch"]

    def stale(_weight, _scale, _chosen):
        raise RuntimeError("Stale Engram helper")

    monkeypatch.setattr(engram, "schedule_rows_batched", stale, raising=False)
    reused = _rows(monkeypatch)
    with pytest.raises(RuntimeError, match="Stale Engram helper"):
        reused.lookup(torch.tensor([[[4, 5]]], dtype=torch.int64))
    assert COUNTERS.memory_engram_advise_fallback == before["memory_engram_advise_fallback"]

    monkeypatch.delenv(REUSE, raising=False)
    monkeypatch.setattr(engram, "schedule_rows_batched", lambda *args: batch_calls.append(tuple(args[2])) or 0, raising=False)
    monkeypatch.setattr(engram.EngramRows, "locked", True)
    row_calls.clear()
    batch_calls.clear()
    locked = _rows(monkeypatch)
    assert locked.one_shot_advice is False
    locked.lookup(torch.tensor([1, 2], dtype=torch.int64))
    assert row_calls == [] and batch_calls == []

    monkeypatch.setattr(engram.EngramRows, "locked", False)
    sparse = _rows(monkeypatch, packed=True, contiguous=False)
    assert sparse.one_shot_advice is False and sparse.weight.is_contiguous() is False
    assert sparse.lookup(torch.tensor([1, 2], dtype=torch.int64)).shape[-1] == 4
    assert batch_calls == []
    assert row_calls == [(1, 2), (1, 2)]
    assert COUNTERS.memory_engram_advise_batch == before["memory_engram_advise_batch"]
